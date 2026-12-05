"""Cycle-level emulator of the Acadia sequencer and the devices on its bus.

SeeQuence draws what a program does on the board by running the assembled program on a model of
the hardware, clock cycle by clock cycle. The model is written from the HDL and acadia's firmware
description, not from the shape of any program: nothing here recognises a runtime, a pulse, a
channel or a program idiom.

Where each part comes from:

* sequencer: ``acadia/logic/src/acadia_sequencer.vhd`` -- instruction fields, the fetch pipeline
  (``pc``, ``pc_wr``, ``instruction_p``, ``instruction``), the two write slots, MASK and the
  condition, the stack, the DSP control registers. Branch and hold costs follow from the fetch
  registers; they are not constants.
* DSP slices: Xilinx UG579 (DSP48E2 multiplexers and ALU modes), with the generics the sequencer
  instantiates them with (PREG = 1; input and control registers off).
* bus: ``acadia/pyacadia/acadia/hdl.py`` (BusDecoder, BusDataport) with the firmware
  configuration. A device added with ``pipeline=True`` sees requests one cycle later; a dataport
  port with ``pipeline: N`` has N register stages; ``decoder_pipeline_miso`` registers the read
  data once more.
* DMA channels: ``acadia_dma.vhd`` (descriptor FIFO, ``running_int``, descriptor loading, the
  output register, the registered status word). The descriptor FIFO's write-to-output latency is
  the firmware configuration's ``dma_fifo_latency`` (acadia's definition: a latency L lets a
  trigger arriving L cycles after the push load it).
* CMACC modules: ``acadia_stream_complex32_macc.vhd`` (input, product and accumulator registers;
  the registered status word).

Values only the board has (a measurement result, the PS GPIO input) are unknown and stay unknown;
a value can be partly unknown (some bits). A branch on an unknown value is decided by the
``decide`` callback (pins or a labelled assumption); nothing is guessed silently.
"""
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

MASK32 = 0xFFFFFFFF
MASK48 = (1 << 48) - 1

# Source / destination major codes (acadia_sequencer.vhd constants = acadia.sequencer enums)
SRC_REG, SRC_REG_LO, SRC_REG_HI, SRC_OP, SRC_PC, SRC_IMM, SRC_EXT, SRC_STACK, SRC_BUS_DATA, \
    SRC_DSP_PATTERN, SRC_DSP_DATA = range(11)
DEST_NONE, DEST_REG, DEST_PC, DEST_MASK, DEST_EXT, DEST_STACK, DEST_BUS_DATA, DEST_BUS_ADDR, \
    DEST_DSP_CFG, DEST_DSP_AB, DEST_DSP_C = range(11)


# ---------------------------------------------------------------------------------------------
# Values: an int, or a word with unknown bits
# ---------------------------------------------------------------------------------------------

class Partial:
    """A 32-bit word whose bits in ``x`` are unknown (``v`` holds the known bits)."""
    __slots__ = ("v", "x")

    def __init__(self, v, x):
        self.x = x & MASK32
        self.v = v & MASK32 & ~self.x

    def __repr__(self):
        return f"Partial(0x{self.v:08X}, unknown 0x{self.x:08X})"


UNKNOWN = Partial(0, MASK32)


def _word(v):
    """Normalise to an int or a Partial (None is fully unknown)."""
    if v is None:
        return UNKNOWN
    if isinstance(v, Partial):
        return v.v if v.x == 0 else v
    return v & MASK32


def _known(v):
    return isinstance(v, int)


def _bits(v):
    """(known value, unknown mask)."""
    return (v.v, v.x) if isinstance(v, Partial) else (v & MASK32, 0)


def _invert(v):
    val, x = _bits(v)
    return _word(Partial(~val, x)) if x else (~val) & MASK32


def _and(a, b):
    av, ax = _bits(a)
    bv, bx = _bits(b)
    # a bit is known if both are known, or either is a known 0
    x = (ax | bx) & ~((~av & ~ax) | (~bv & ~bx))
    return _word(Partial(av & bv, x)) if x else av & bv


def _xor(a, b):
    av, ax = _bits(a)
    bv, bx = _bits(b)
    return _word(Partial(av ^ bv, ax | bx)) if (ax | bx) else av ^ bv


def _any_set(v):
    """``or_reduce``: True, False, or None if it depends on unknown bits."""
    val, x = _bits(v)
    if val:
        return True
    return None if x else False


# ---------------------------------------------------------------------------------------------
# Instructions
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Instr:
    """One 128-bit instruction word, split as acadia_sequencer.vhd's decoder does."""
    conditional: bool       # bit 112: STC (slot 1 written only if the condition holds)
    push_return: bool       # bit 104
    s1: int
    s1m: int
    s2: int
    s2m: int
    d1: int
    d1m: int
    d2: int
    d2m: int
    op_sel: int             # bits 71-68: condition_invert, and, xor, premask_invert
    cep_en: bool            # bit 67
    cep: int                # bits 66-64
    imm1: int
    imm2: int

    def is_hold(self):
        """Slot 1 writes the PC in hold mode (destination minor bit 1): the instruction register
        keeps this instruction, so it executes again next cycle."""
        return self.d1 == DEST_PC and bool(self.d1m & 0b10)


NOP = Instr(False, False, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, 0, 0, 0)


def decode(word):
    """An :class:`Instr` from a 128-bit word (acadia's ``STP.assemble`` packs ``<IIQ``: imm2,
    imm1, then the upper 64 bits)."""
    def f(hi, lo):
        return (word >> lo) & ((1 << (hi - lo + 1)) - 1)
    s1, s2, d1, d2 = f(103, 96), f(95, 88), f(87, 80), f(79, 72)
    return Instr(bool(f(112, 112)), bool(f(104, 104)), (s1 >> 3) & 0xF, s1 & 7, (s2 >> 3) & 0xF,
                 s2 & 7, (d1 >> 3) & 0xF, d1 & 7, (d2 >> 3) & 0xF, d2 & 7, f(71, 68),
                 bool(f(67, 67)), f(66, 64), f(63, 32), f(31, 0))


def sequencer_of(acadia):
    sequencers = list(acadia._sequencer_type.instances)
    if len(sequencers) != 1:
        raise ValueError(f"expected one sequencer, found {len(sequencers)}")
    return sequencers[0]


def program_words(acadia):
    """The program exactly as acadia assembles it for the board (the bytes ``assembled.log``
    holds)."""
    seq = sequencer_of(acadia)
    return [decode(int.from_bytes(ins.assemble(), "little")) for ins in seq._compiled_program]


# ---------------------------------------------------------------------------------------------
# DSP slices (Xilinx UG579, as instantiated by acadia_sequencer.vhd)
#   configuration word (acadia DSPConfiguration): bits 3-0 ALUMODE, 12-4 OPMODE, 13 CARRYIN,
#   14 reset P (applied with the write), 15 CEP, 16 with 15: CEP for one cycle only.
# ---------------------------------------------------------------------------------------------

def _sext(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def dsp_output(cfg, ab, c, p, pcin):
    """``P`` after one enabled clock (USE_MULT = NONE, so M = 0); None if it needs an unknown
    operand."""
    opmode = (cfg >> 4) & 0x1FF
    x_sel, y_sel, z_sel, w_sel = opmode & 3, (opmode >> 2) & 3, (opmode >> 4) & 7, (opmode >> 7) & 3
    alu, cin = cfg & 0xF, (cfg >> 13) & 1
    need = []
    x = p if x_sel == 2 else (ab if x_sel == 3 else 0)
    if x_sel in (2, 3):
        need.append(x)
    y = c if y_sel == 3 else (MASK48 if y_sel == 2 else 0)
    if y_sel == 3:
        need.append(y)
    z = {1: pcin, 5: pcin, 2: p, 4: p, 6: p, 3: c}.get(z_sel, 0)
    if z_sel:
        need.append(z)
    w = p if w_sel == 1 else (c if w_sel == 3 else 0)
    if w_sel in (1, 3):
        need.append(w)
    if any(v is None for v in need):
        return None
    if z_sel in (5, 6):
        z = _sext(z, 48) >> 17
    if alu == 0b0000:
        out = z + w + x + y + cin
    elif alu == 0b0011:
        out = z - (w + x + y + cin)
    elif alu == 0b0001:
        out = -z + (w + x + y + cin) - 1
    elif alu == 0b0010:
        out = -(z + w + x + y + cin) - 1
    elif alu in (0b0100, 0b0101, 0b0110, 0b0111, 0b1100, 0b1101, 0b1110, 0b1111):
        # two-input logic on X and Z (UG579 table 2-12); ALUMODE bit 0 inverts Z;
        # Y = 0: XOR / XNOR / AND / NAND, Y = all ones: OR / NOR
        if alu & 1:
            z ^= MASK48
        base = alu & 0b1110
        if base == 0b0100:
            out = x ^ z
        elif base == 0b0110:
            out = ~(x ^ z)
        elif base == 0b1100:
            out = (x | z) if y_sel == 2 else (x & z)
        else:
            out = ~(x | z) if y_sel == 2 else ~(x & z)
    else:
        return None
    return out & MASK48


@dataclass
class DSP:
    """A DSP slice with the sequencer's registers in front of it (``dsp_ab_reg``, ``dsp_c_reg``,
    ``dsp_cfg_reg``); unknown values are None."""
    ab: Optional[int] = 0
    c: Optional[int] = 0
    cfg: Optional[int] = 0
    p: Optional[int] = 0


# ---------------------------------------------------------------------------------------------
# The sequencer
# ---------------------------------------------------------------------------------------------

class EmulationStop(Exception):
    pass


class Sequencer:
    """Register-level model of acadia_sequencer.vhd. ``step(t)`` evaluates cycle ``t`` (the
    instruction register executes), then applies the rising edge that ends the cycle, as the
    VHDL processes do.

    ``bus.read(t)`` gives ``mem_bus_miso`` during cycle ``t``; ``bus.drive(t, addr, data, wr,
    en)`` receives the bus master registers as they are during cycle ``t``.
    ``decide(addr, cond, ins)`` decides a conditional instruction whose condition is unknown or
    that belongs to a construct the user pinned; it returns True to write slot 1.
    """

    def __init__(self, program, bus, decide, pipeline_stages=1, num_dsp=8, stack_size=8):
        self.program = program
        self.bus = bus
        self.decide = decide
        self.n_pipe = pipeline_stages
        # reset state (nrst = '0')
        self.pc = 0
        self.pc_wr = True
        self.ipipe = [(NOP, None)] * pipeline_stages
        self.ir = (NOP, None)                   # (instruction, its program address)
        self.dout = (NOP, None)                 # instruction memory output (one-cycle read)
        self.r = [0] * 8
        self.mask = 0
        self.bus_addr = 0
        self.bus_data = 0
        self.stack = [0] * stack_size
        self.sp = 0
        self.stack_in = 0
        self.push_d = False
        self.stack_out = 0
        self.stack_size = stack_size
        self.dsp = [DSP() for _ in range(num_dsp)]
        self.problems = []
        self.forced = {}                        # ("REG"|"DSP", n) -> value every read returns
        self.loads = {}                         # ("REG"|"DSP", n) -> [(bus source, value)]

    def _source(self, major, minor, imm, t, masked):
        if major == SRC_REG:
            return self.forced.get(("REG", minor), self.r[minor])
        if major in (SRC_REG_LO, SRC_REG_HI):
            v = self.forced.get(("REG", minor), self.r[minor])
            if not _known(v):
                val, x = _bits(v)
                sh = 16 if major == SRC_REG_HI else 0
                return _word(Partial((val >> sh) & 0xFFFF, (x >> sh) & 0xFFFF))
            return (v >> 16) & 0xFFFF if major == SRC_REG_HI else v & 0xFFFF
        if major == SRC_OP:
            return masked
        if major == SRC_PC:
            return self.pc
        if major == SRC_IMM:
            return imm
        if major == SRC_STACK:
            return self.stack_out
        if major == SRC_BUS_DATA:
            return _word(self.bus.read(t))
        if major == SRC_DSP_DATA:
            if ("DSP", minor) in self.forced:
                return self.forced[("DSP", minor)]
            p = self.dsp[minor].p
            return UNKNOWN if p is None else p & MASK32
        if major == SRC_EXT:
            return UNKNOWN                     # PS GPIO input
        return 0                               # SRC_DSP_PATTERN and unused codes: not wired

    def step(self, t):
        """Execute cycle ``t``. Returns an event dict for a real instruction, else None."""
        ins, addr = self.ir
        src2 = 0 if ins.s2 == SRC_OP else self._source(ins.s2, ins.s2m, ins.imm2, t, None)
        pre = _invert(src2) if ins.op_sel & 1 else src2
        mode = (ins.op_sel >> 1) & 3
        masked = _xor(pre, self.mask) if mode == 1 else (_and(pre, self.mask) if mode == 2 else pre)
        any_set = _any_set(masked)
        cond = None if any_set is None else (any_set != bool(ins.op_sel & 8))
        # the same condition with the unknown bits read as 0 (the default for an assumption)
        cond0 = cond if cond is not None else (bool(_bits(masked)[0]) != bool(ins.op_sel & 8))
        src1 = self._source(ins.s1, ins.s1m, ins.imm1, t, masked)
        if ins.d1 == DEST_NONE:
            en1 = False
        elif ins.conditional:
            en1 = self.decide(addr, cond, ins, cond0)
        else:
            en1 = True
        en2 = ins.d2 != DEST_NONE
        event = None if addr is None else {"addr": addr, "t": t, "cond": cond, "en1": en1}
        pc_before = self.pc

        # ---- instruction_proc ----
        mem_dout = self.dout
        self.dout = (self.program[self.pc], self.pc) if 0 <= self.pc < len(self.program) else (NOP, self.pc)
        pc_slot = (1 if en1 and ins.d1 == DEST_PC else (2 if en2 and ins.d2 == DEST_PC else 0))
        if pc_slot:
            minor, value = (ins.d1m, src1) if pc_slot == 1 else (ins.d2m, src2)
            if not _known(value):
                self.problems.append(f"@{addr}: PC written from an unknown value")
                raise EmulationStop("branch to an unknown address")
            self.pc_wr = True
            self.ipipe = [(NOP, None)] * self.n_pipe
            self.pc = (value & 0xFFFF) if not (minor & 1) else (self.pc + value) & 0xFFFF
            if not (minor & 0b10):
                self.ir = (NOP, None)
            if event is not None:
                event["pc"] = ("hold" if minor & 0b10 else "branch", self.pc)
        elif self.pc_wr:
            self.pc = (self.pc + 1) & 0xFFFF
            self.pc_wr = False
            self.ipipe = [(NOP, None)] * self.n_pipe
            self.ir = (NOP, None)
        else:
            self.pc = (self.pc + 1) & 0xFFFF
            out = self.ipipe[-1]
            self.ipipe = [mem_dout] + self.ipipe[:-1]
            self.ir = out

        def slot(dest, minor=None):
            if en1 and ins.d1 == dest and (minor is None or ins.d1m == minor):
                return True, src1
            if en2 and ins.d2 == dest and (minor is None or ins.d2m == minor):
                return True, src2
            return False, None

        # what a register or DSP input loaded from the bus came from (for labels only)
        for en, d, dm, s_, v in ((en1, ins.d1, ins.d1m, ins.s1, src1), (en2, ins.d2, ins.d2m, ins.s2, src2)):
            if en and s_ == SRC_BUS_DATA and d in (DEST_REG, DEST_DSP_AB):
                key = ("REG" if d == DEST_REG else "DSP", dm)
                self.loads.setdefault(key, []).append((self.bus.source_of(t), v if _known(v) else None))

        # ---- reg_proc ----
        if en1 and ins.d1 == DEST_REG:
            self.r[ins.d1m] = _word(src1)
        elif en2 and ins.d2 == DEST_REG:
            self.r[ins.d2m] = _word(src2)

        # ---- bus_regs_proc: the bus sees these registers during cycle t + 1 ----
        has_addr, a = slot(DEST_BUS_ADDR)
        if has_addr:
            self.bus_addr = a
        has_data, d = slot(DEST_BUS_DATA)
        if has_data:
            self.bus_data = d
        self.bus.drive(t + 1, self.bus_addr, self.bus_data, has_data, has_addr)
        if event is not None and has_addr:
            event["bus"] = (self.bus_addr, self.bus_data if has_data else None, has_data)

        # ---- mask_proc ----
        has_mask, m = slot(DEST_MASK)
        if has_mask:
            self.mask = _word(m)

        # ---- stack ----
        pop = (ins.s1 == SRC_STACK and en1) or (ins.s2 == SRC_STACK and en2)
        push = slot(DEST_STACK)[0] or ins.push_return
        if self.push_d:
            self.stack[self.sp] = self.stack_in
        if push and not pop:
            if self.sp == self.stack_size - 1:
                self.problems.append(f"@{addr}: stack overflow")
            new_sp = (self.sp + 1) % self.stack_size
        elif pop and not push:
            if self.sp == 0:
                self.problems.append(f"@{addr}: return from an empty stack (the board reads a stale entry)")
            new_sp = (self.sp - 1) % self.stack_size
        else:
            new_sp = self.sp
        has_stack, s = slot(DEST_STACK)
        if has_stack:
            self.stack_in = s
        elif ins.push_return:
            # "Minus 1 because we lose 2 instructions due to instruction memory latency"
            self.stack_in = (pc_before - 1) & 0xFFFF
        self.push_d = push
        self.stack_out = self.stack[self.sp]
        self.sp = new_sp

        # ---- DSP slices ----
        new_p = []
        for i, dsp in enumerate(self.dsp):
            written, cfg_word = slot(DEST_DSP_CFG, i)
            rstp = written and _known(cfg_word) and bool(cfg_word >> 14 & 1)
            if written and not _known(cfg_word):
                rstp = None
            cep = (ins.cep_en and ins.cep == i) or (dsp.cfg is not None and bool(dsp.cfg >> 15 & 1))
            if rstp:
                new_p.append(0)
            elif rstp is None:
                new_p.append(None)
            elif cep:
                pcin = self.dsp[i - 1].p if i > 0 else 0
                new_p.append(None if dsp.cfg is None else dsp_output(dsp.cfg, dsp.ab, dsp.c, dsp.p, pcin))
            else:
                new_p.append(dsp.p)
        for i, dsp in enumerate(self.dsp):
            dsp.p = new_p[i]
            written, cfg_word = slot(DEST_DSP_CFG, i)
            if written:
                dsp.cfg = cfg_word if _known(cfg_word) else None
            elif dsp.cfg is not None and (dsp.cfg >> 15) & 3 == 3:
                dsp.cfg &= ~(3 << 15)          # a one-cycle CEP pulse clears itself
            written, ab = slot(DEST_DSP_AB, i)
            if written:
                dsp.ab = _sext(ab, 32) & MASK48 if _known(ab) else None
            written, c = slot(DEST_DSP_C, i)
            if written:
                dsp.c = _sext(c, 32) & MASK48 if _known(c) else None
        return event

    @property
    def idle_hold(self):
        """The instruction register holds a hold instruction that is holding, nothing is in the
        fetch pipeline and no DSP counts on its own: until a bus value changes, every cycle is
        the same, so cycles can be skipped."""
        ins, _ = self.ir
        return (ins.is_hold() and self.pc_wr and not ins.cep_en
                and not any(d.cfg is not None and (d.cfg >> 15) & 1 for d in self.dsp))


# ---------------------------------------------------------------------------------------------
# DMA channel (acadia_dma.vhd)
# ---------------------------------------------------------------------------------------------

@dataclass
class Descriptor:
    """One command written to a DMA's command port (din(33 downto 32) = the port offset)."""
    ctype: int              # 0 ARB_CONT, 1 ARB (new address), 2 fixed (CONST_CONT), 3 dwell
    word: object            # the 32-bit command word, or unknown
    push_cycle: int         # cycle the FIFO write enable is high
    visible: int            # first cycle it is at the FIFO output (push_cycle + dma_fifo_latency)
    push_addr: Optional[int] = None     # program address of the writing instruction
    read: Optional[int] = None          # edge (cycle) at which the DMA pulled it
    owner: Optional[tuple] = None       # (block index, its n-th execution) that pushed it
    path: tuple = ()                    # pass of every enclosing construct when it was pushed

    @property
    def length(self):
        """Cycles it plays: (word bits 15-0) + 1 for ARB / ARB_CONT, word + 1 for fixed / dwell."""
        if not _known(self.word):
            return None
        return (self.word & 0xFFFF) + 1 if self.ctype in (0, 1) else self.word + 1

    @property
    def blank(self):
        return self.ctype == 3


@dataclass
class Played:
    """A descriptor as it left the DMA: output valid from ``start`` (cycles) for ``length``."""
    descriptor: Descriptor
    start: int
    length: int

    @property
    def stop(self):
        return self.start + self.length


class DmaChannel:
    """acadia_dma.vhd, edge by edge. State is kept as "during cycle ``self.c``"; ``advance(to)``
    applies the edges of cycles ``self.c .. to - 1``, jumping over cycles where nothing changes.

    * ``fifo_rd = (trigger and not running) or (done and running)``; a descriptor is loaded on
      ``(trigger and not running) or (done and not fifo_empty)`` -- from the FIFO output even when
      the FIFO is empty (the output then still shows the last descriptor read).
    * ``running`` is cleared on ``done and fifo_empty`` (or reset), set on ``trigger``.
    * While running, the remaining-length counter decrements every edge; after the last
      descriptor it wraps past 0.
    * The output (and its valid) is registered once: a descriptor active in cycle c plays in c + 1.
    * The status word is registered once (``bus_miso_proc``).
    """

    def __init__(self, name, fifo_latency, fifo_depth):
        self.name = name
        self.fifo_latency = fifo_latency
        # xpm_fifo_sync in fwft mode holds DESCRIPTOR_FIFO_DEPTH + 2 words (UG974) and ignores
        # writes while full
        self.capacity = fifo_depth + 2
        self.overflows = 0
        self.descriptors = []
        self.queue = deque()
        self.triggers = []          # cycles in which ``trigger`` is high
        self.resets = []            # cycles in which ``rst_int`` is high
        self.c = 0
        self.run = False
        self.lm1 = 0
        self.cur = None
        self.cur_start = None       # first active cycle of the current descriptor
        self.last_out = None        # the FIFO output after the last read (stale output)
        self.run_hist = []          # [first cycle running, last cycle running + 1)
        self.played = []
        self.problems = []
        self._trig_i = 0
        self._rst_i = 0

    def _check_not_past(self, cycle, what):
        if cycle < self.c:
            raise RuntimeError(f"{self.name}: {what} for cycle {cycle} arrived after the channel had"
                               f" applied cycle {self.c - 1} (emulator bug)")

    def push(self, cycle, ctype, word, push_addr):
        self._check_not_past(cycle + self.fifo_latency, "a descriptor")
        self.advance(cycle)
        if len(self.queue) >= self.capacity:
            self.overflows += 1
            message = (f"{self.name}: its command queue is full ({self.capacity} commands), so "
                       f"{self.overflows} command{'s' if self.overflows > 1 else ''} pushed into it "
                       f"{'are' if self.overflows > 1 else 'is'} lost and do{'' if self.overflows > 1 else 'es'} "
                       f"not play (the first at cycle {self._first_overflow[0] if self.overflows > 1 else cycle},"
                       f" instruction {self._first_overflow[1] if self.overflows > 1 else push_addr})")
            if self.overflows == 1:
                self._first_overflow = (cycle, push_addr)
                self._overflow_at = len(self.problems)
                self.problems.append(message)
            else:
                self.problems[self._overflow_at] = message
            return None
        d = Descriptor(ctype, word, cycle, cycle + self.fifo_latency, push_addr)
        self.descriptors.append(d)
        self.queue.append(d)
        if not _known(word):
            self.problems.append(f"{self.name}: command word from an unknown value (instruction {push_addr})")
        elif (word & 0xFFFF if ctype in (0, 1) else word) == (0xFFFF if ctype in (0, 1) else 0xFFFFFFFF):
            self.problems.append(f"{self.name}: a command with an all-ones length field ({d.length} cycles,"
                                 f" instruction {push_addr}): a length of 0 stored as length - 1 wraps to"
                                 f" the longest command")
        return d

    def trigger(self, cycle):
        self._check_not_past(cycle, "a trigger")
        self.triggers.append(cycle)

    def reset(self, cycle):
        self._check_not_past(cycle, "a reset")
        self.resets.append(cycle)

    def _save(self):
        return (self.c, self.run, self.lm1, self.cur, self.cur_start, self.last_out,
                len(self.run_hist), list(self.run_hist[-1]) if self.run_hist else None,
                len(self.played), len(self.problems), [(d, d.read) for d in self.queue],
                self._trig_i, self._rst_i, self.overflows)

    def _restore(self, saved):
        (self.c, self.run, self.lm1, self.cur, self.cur_start, self.last_out,
         n_hist, last_hist, n_played, n_problems, queue, self._trig_i, self._rst_i,
         self.overflows) = saved
        del self.run_hist[n_hist:]
        if last_hist is not None:
            self.run_hist[-1][:] = last_hist
        del self.played[n_played:]
        del self.problems[n_problems:]
        for d, read in queue:
            d.read = read
        self.queue = deque(d for d, _ in queue)

    def _head(self, e):
        return self.queue[0] if self.queue and self.queue[0].visible <= e else None

    def _next_input(self, after, events, index):
        while index < len(events) and events[index] < after:
            index += 1
        return (events[index] if index < len(events) else None), index

    def advance(self, to):
        while self.c < to:
            e = self.c
            nxt_trig, self._trig_i = self._next_input(e, self.triggers, self._trig_i)
            nxt_rst, self._rst_i = self._next_input(e, self.resets, self._rst_i)
            # the next edge at which anything can change
            if self.run:
                # a command of unknown length never ends (done needs lm1 = 0); only a reset
                # changes the channel then
                candidates = [e + self.lm1] if self.lm1 is not None else []
            else:
                candidates = [nxt_trig] if nxt_trig is not None else []
            if nxt_rst is not None:
                candidates.append(nxt_rst)
            target = min(candidates) if candidates else to
            if target > e:
                jump = min(target, to)
                if self.run and self.lm1 is not None:
                    self.lm1 -= jump - e
                self.c = jump
                continue
            self._edge(e, nxt_trig == e, nxt_rst == e)
            self.c = e + 1

    def _close(self, e):
        """The current descriptor's last active cycle is ``e``."""
        if self.cur is not None and self.cur_start is not None:
            length = e - self.cur_start + 1
            self.played.append(Played(self.cur, self.cur_start + 1, length))
        self.cur_start = None

    def _edge(self, e, trig, rst):
        head = self._head(e)
        empty = head is None
        done = self.lm1 == 0 if self.lm1 is not None else False
        load = (trig and not self.run) or (done and not empty)
        rd = (trig and not self.run) or (done and self.run)
        if rst:
            new_run = False
        elif done and empty:
            new_run = False
        elif trig:
            new_run = True
        else:
            new_run = self.run
        was_run = self.run
        if load:
            if was_run:
                self._close(e)
            source = head if head is not None else self.last_out
            self.cur = source
            if source is None:
                self.lm1 = None
                if new_run:
                    self.problems.append(f"{self.name}: triggered with nothing ever queued (cycle {e})")
            else:
                self.lm1 = None if source.length is None else source.length - 1
                if head is None and new_run:
                    self.problems.append(f"{self.name}: triggered with an empty descriptor FIFO at cycle {e};"
                                         f" the hardware replays the last descriptor's fields")
            if new_run:
                self.cur_start = e + 1
        elif was_run:
            self.lm1 = None if self.lm1 is None else (self.lm1 - 1) & MASK32
        if was_run and not new_run:
            self._close(e)
            self.run_hist[-1][1] = e + 1
        if new_run and not was_run:
            self.run_hist.append([e + 1, None])
        if rd and head is not None:
            head.read = e
            self.queue.popleft()
            self.last_out = head
        if rst:
            for d in self.queue:
                d.read = -1               # cleared by the FIFO reset, never played
            self.queue.clear()
        self.run = new_run

    @property
    def idle(self):
        """Nothing was ever pushed, triggered or reset: ``running`` and the count stay 0."""
        return not (self.descriptors or self.triggers or self.resets)

    def flag_change_after(self, after):
        """The first cycle > ``after`` in which ``running`` or the FIFO count differs from the
        cycle before, given the inputs received so far. The channel looks ahead and comes back:
        inputs can still arrive for any cycle after the one it had reached."""
        if self.idle:
            return None
        saved = self._save()
        try:
            return self._flag_change_after(after)
        finally:
            self._restore(saved)

    def _flag_change_after(self, after):
        for _ in range(10_000):
            cands = []
            for a, b in reversed(self.run_hist):
                if b is not None and b <= after:
                    break
                cands += [a, b]
            for d in reversed(self.descriptors):
                if d.read is not None and 0 <= d.read < after:
                    break
                cands.append(d.visible)
                if d.read is not None and d.read >= 0:
                    cands.append(d.read + 1)
            known = [x for x in cands if x is not None and x > after]
            horizon = min(known) if known else None
            # the next edge not yet applied at which the state can change
            if self.run:
                pending = self.c + self.lm1 if self.lm1 is not None else None
            else:
                pending, self._trig_i = self._next_input(self.c, self.triggers, self._trig_i)
            rst, self._rst_i = self._next_input(self.c, self.resets, self._rst_i)
            if rst is not None:
                pending = rst if pending is None else min(pending, rst)
            if pending is None or (horizon is not None and horizon <= pending):
                return horizon
            self.advance(pending + 1)
        return None

    # -- flags as registered in cycle c --
    def running_at(self, c):
        for a, b in reversed(self.run_hist):
            if a <= c and (b is None or c < b):
                return True
            if b is not None and b <= c:
                return False
        return False

    def count_at(self, c):
        n = 0
        for d in reversed(self.descriptors):
            if d.read is not None and 0 <= d.read < c:
                break                       # read before c, and so is every older one (FIFO)
            if d.visible <= c and d.read != -1:
                n += 1
        return n

    def status_at(self, c):
        """``master_bus_miso`` during cycle ``c``: the flags of cycle ``c - 1`` (bus_miso_proc).
        Bit 0 running, 1 FIFO empty, 2 full, 3 almost empty, 4 almost full."""
        n = self.count_at(c - 1)
        # full / almost full count the two output-stage words of the first-word-fall-through FIFO
        # too (UG974), so the flags sit at capacity and capacity - 1
        return (int(self.running_at(c - 1)) | (int(n == 0) << 1) | (int(n >= self.capacity) << 2)
                | (int(n <= 1) << 3) | (int(n >= self.capacity - 1) << 4))


# ---------------------------------------------------------------------------------------------
# Devices on the sequencer bus
# ---------------------------------------------------------------------------------------------

class Device:
    """A device as the bus decoder sees it. ``write(cycle, local, data)`` receives a request
    that reached the device during ``cycle``; ``miso(cycle, local)`` is its read data then."""
    name = ""

    def write(self, cycle, local, data, addr):
        pass

    def miso(self, cycle, local):
        return UNKNOWN

    def change_after(self, cycle):
        """The first cycle > ``cycle`` at which ``miso`` can differ, given no new requests
        (None: never)."""
        return None


class DmaDevice(Device):
    """The DMA register interface: a write with address bit 2 clear pushes a descriptor of type
    ``addr(1 downto 0)``; with bit 2 set it loads ``rst_int`` (reset next cycle)."""

    def __init__(self, name, channel):
        self.name = name
        self.channel = channel

    def write(self, cycle, local, data, addr):
        if local & 4:
            if not _known(data) or data & 1:
                self.channel.reset(cycle + 1)
        else:
            return self.channel.push(cycle, local & 3, data, addr)
        return None

    def miso(self, cycle, local):
        self.channel.advance(cycle)
        return self.channel.status_at(cycle)

    def change_after(self, cycle):
        # the status word is registered once: a flag change in cycle x shows in x + 1
        nxt = self.channel.flag_change_after(cycle - 1)
        return None if nxt is None else nxt + 1


class TriggerDataport(Device):
    """``dma_trigger``: a GATE_RESET output dataport; bit k drives DMA k (DACs 0-15, ADCs 16-31)
    through ``pipeline[k]`` register stages."""
    name = "dma_trigger"

    def __init__(self, channels, pipeline):
        self.channels = channels        # bit -> DmaChannel
        self.pipeline = pipeline

    def write(self, cycle, local, data, addr):
        if not _known(data):
            raise EmulationStop("DMA trigger mask from an unknown value")
        for bit, ch in self.channels.items():
            if data >> bit & 1:
                ch.trigger(cycle + self.pipeline[bit])

    def miso(self, cycle, local):
        return 0


class RunningDataport(Device):
    """``dma_running``: input dataport; bit k is DMA k's ``running`` through ``pipeline[k]``
    register stages."""
    name = "dma_running"

    def __init__(self, channels, pipeline):
        self.channels = channels
        self.pipeline = pipeline

    def miso(self, cycle, local):
        word = 0
        for bit, ch in self.channels.items():
            if ch.idle:
                continue
            c = cycle - self.pipeline[bit]
            ch.advance(c + 1)
            if ch.running_at(c):
                word |= 1 << bit
        return word

    def change_after(self, cycle):
        best = None
        for bit, ch in self.channels.items():
            if ch.idle:
                continue
            nxt = ch.flag_change_after(cycle - self.pipeline[bit])
            if nxt is not None:
                nxt += self.pipeline[bit]
                best = nxt if best is None else min(best, nxt)
        return best


class CacheDevice(Device):
    """The sequencer cache memory: a synchronous memory (read latency 1) with
    ``bus_port_input_pipeline`` / ``bus_port_output_pipeline`` stages."""
    name = "cache"

    def __init__(self, words, in_pipe, out_pipe):
        self.words = words                  # {word index: value}
        self.in_pipe = in_pipe
        self.out_pipe = out_pipe
        self.addr_hist = {}

    def write(self, cycle, local, data, addr):
        self.words[local] = data

    def miso(self, cycle, local_at):
        # the word whose address reached the memory in_pipe + 1 + out_pipe cycles earlier
        local = local_at(cycle - self.in_pipe - 1 - self.out_pipe)
        if local is None:
            return UNKNOWN
        v = self.words.get(local)
        return UNKNOWN if v is None else v


class CmaccRegisters(Device):
    """``module<k>_registers`` of a CMACC (acadia_stream_complex32_macc.vhd). Only the
    'accumulator done' bit (18 of address 2) is known: it is set by the capture stream's last
    sample and cleared by writing bit 18 = 0. Accumulator values and their sign bits are
    measurement results (unknown)."""

    def __init__(self, name, channel, stream_latency):
        self.name = name
        self.channel = channel              # the ADC DmaChannel feeding this module, or None
        self.stream_latency = stream_latency
        self.clears = []                    # cycles at whose edge done <= mosi(18)

    def write(self, cycle, local, data, addr):
        if local & 3 == 2:
            bit = None if not _known(data) else (data >> 18) & 1
            self.clears.append((cycle, bit))

    def _done_during(self, c):
        """``accumulator_done_int`` during cycle c."""
        last_write = None
        for cycle, bit in self.clears:
            if cycle < c:
                last_write = (cycle, bit)
        if last_write is not None and last_write[1] is None:
            return None
        since = last_write[0] if last_write is not None else -1
        if last_write is not None and last_write[1] == 1:
            return True
        if self.channel is None:
            return None
        # set at the edge where product_valid and product_last: the capture's last sample at the
        # module input in cycle a sets done at edge a + 2 (input and product registers)
        self.channel.advance(c)
        for p in self.channel.played:
            if p.descriptor.blank:
                continue
            a = p.stop - 1 + self.stream_latency
            if a + 2 > since and a + 2 < c:
                return True
        return False

    def miso(self, cycle, local):
        if local & 3 != 2:
            return UNKNOWN
        done = self._done_during(cycle - 1)             # registers_read_proc is registered
        if done is None:
            return UNKNOWN
        # bits 16-24 hold flags, sign bits and modes; only bit 18 is modelled
        return _word(Partial(int(done) << 18, MASK32 & ~(1 << 18)))

    def change_after(self, cycle):
        if self.channel is None:
            return None
        self.channel.advance(cycle)
        times = [p.stop - 1 + self.stream_latency + 2 + 2 for p in self.channel.played if not p.descriptor.blank]
        if self.channel.run and self.channel.lm1 is not None:
            # still capturing: the end of the current descriptor is known
            times.append(self.channel.c + self.channel.lm1 + 1 + self.stream_latency + 2 + 2)
        times += [cyc + 2 for cyc, _ in self.clears]
        later = [x for x in times if x > cycle]
        return min(later) if later else None


# ---------------------------------------------------------------------------------------------
# The bus decoder (hdl.py BusDecoder.generate_hdl)
# ---------------------------------------------------------------------------------------------

class Bus:
    """The sequencer bus decoder. Devices occupy equal, power-of-two regions in the order they
    were added; only the region bits are decoded. A device added with ``pipeline=True`` gets its
    request registered once (and is enabled whenever the address register points at it, not only
    in the cycle the address was written); the read multiplexer is registered once with
    ``decoder_pipeline_miso``."""

    def __init__(self, regions, low_bit, region_count, miso_pipeline):
        self.regions = regions              # region index -> (device, pipelined, base address)
        self.low_bit = low_bit
        self.region_mask = region_count - 1
        self.miso_pipeline = miso_pipeline
        self.addr_changes = [(-1, 0)]       # (first cycle, master address) with the address held
        self.pc = None                      # program address of the instruction now executing
        self.owner = None                   # (block, execution) whose instructions are running
        self.path_of = None                 # callable: the construct path of self.pc

    def _region(self, addr):
        if not _known(addr):
            return None, None
        dev = self.regions.get((addr >> self.low_bit) & self.region_mask)
        return dev, addr & ((1 << self.low_bit) - 1)

    def address_at(self, cycle):
        for start, addr in reversed(self.addr_changes):
            if start <= cycle:
                return addr
        return 0

    def drive(self, cycle, addr, data, wr, en):
        """The master registers during ``cycle``."""
        last = self.addr_changes[-1][1]
        if (addr != last) if (_known(addr) and _known(last)) else (addr is not last):
            self.addr_changes.append((cycle, addr))
        if not wr:
            return
        entry, local = self._region(addr)
        if entry is None:
            if not _known(addr):
                raise EmulationStop("bus write to an unknown address")
            return
        device, pipelined, _base = entry
        if not pipelined and not en:
            return                              # the device's enable is master_bus_en
        at = cycle + (1 if pipelined else 0)
        pushed = device.write(at, local, data, self.pc)
        if isinstance(device, DmaDevice) and pushed is not None:
            pushed.owner = self.owner
            pushed.path = self.path_of() if self.path_of is not None else ()

    def read(self, cycle):
        c = cycle - (1 if self.miso_pipeline else 0)
        entry, local = self._region(self.address_at(c))
        if entry is None:
            return UNKNOWN
        device, pipelined, _base = entry
        if isinstance(device, CacheDevice):
            def local_at(cc):
                e, loc = self._region(self.address_at(cc - (1 if pipelined else 0)))
                return loc if e is not None and e[0] is device else None
            return device.miso(c, local_at)
        return device.miso(c, local)

    def source_of(self, cycle):
        """(device name, word or local address) the read data of ``cycle`` comes from."""
        c = cycle - (1 if self.miso_pipeline else 0)
        entry, local = self._region(self.address_at(c))
        if entry is None:
            return None
        device, pipelined, _base = entry
        if isinstance(device, CacheDevice):
            e, loc = self._region(self.address_at(c - device.in_pipe - 1 - device.out_pipe
                                                  - (1 if pipelined else 0)))
            return ("cache", loc if e is not None and e[0] is device else None)
        return (getattr(device, "name", str(device)), local)

    def next_change(self, cycle):
        """With the address held and no new requests: the first cycle > ``cycle`` at which the
        read data can differ (None: never)."""
        c = cycle - (1 if self.miso_pipeline else 0)
        entry, _local = self._region(self.address_at(c))
        if entry is None:
            return None
        nxt = entry[0].change_after(c)
        return None if nxt is None else nxt + (1 if self.miso_pipeline else 0)


def bus_spec(acadia):
    """Everything the bus model needs from acadia's firmware description, as plain data."""
    fw = acadia._firmware
    decoder = fw.sequencer_bus_decoder
    seq_bus = fw["sequencer_bus"]
    mem = fw["sequencer_cache_memory"]
    return {
        "devices": [(obj.name, int(obj.size), bool(pipelined), int(obj.address().value()))
                    for obj, pipelined in decoder._bus_objects],
        "trigger_pipeline": list(seq_bus["dma_trigger_dataport"]["pipeline"]),
        "running_pipeline": list(seq_bus["dma_running_dataport"]["pipeline"]),
        "miso_pipeline": bool(seq_bus["decoder_pipeline_miso"]),
        "fifo_latency": {"dac": list(fw["rfdc"]["dac"]["dma_fifo_latency"]),
                         "adc": list(fw["rfdc"]["adc"]["dma_fifo_latency"])},
        "fifo_depth": {"dac": list(fw["rfdc"]["dac"]["dma_fifo_depth"]),
                       "adc": list(fw["rfdc"]["adc"]["dma_fifo_depth"])},
        "cache_pipeline": (int(mem["bus_port_input_pipeline"]), int(mem["bus_port_output_pipeline"])),
        "streams": stream_sources(acadia),
        "stream_switches": stream_switches(acadia),
    }


#: Output latency of a Xilinx AXI4-Stream Switch (PG085: one cycle for the TDEST decode, one for
#: the arbiter grant). An ADC's capture stream reaches its CMACC through one switch when the
#: firmware wires it straight into the stream processing path, through two when it goes via the
#: ADC switch (firmware.py): 2 or 4 cycles (the loopback case cmacc_feedback measures both).
AXIS_SWITCH_LATENCY = 2


def build_bus(spec, cache_words, stream_latency=None):
    """The bus, its devices and the DMA channels from :func:`bus_spec`.
    Returns (bus, {channel name: DmaChannel}). ``stream_latency`` replaces the CMACC stream
    path latency from the firmware (all modules), for sensitivity checks."""
    devices = spec["devices"]
    max_size = 1
    while max_size < max(size for _n, size, _p, _a in devices):
        max_size <<= 1
    region_count = 1
    while region_count < len(devices):
        region_count <<= 1
    channels, by_bit, regions = {}, {}, {}
    for i, (name, _size, pipelined, base) in enumerate(devices):
        if name.endswith("_dma") and name[:3] in ("dac", "adc"):
            kind, num = name[:3], int(name[3:-4])
            ch = DmaChannel(f"{kind.upper()}{num}", spec["fifo_latency"][kind][num],
                            spec["fifo_depth"][kind][num])
            channels[ch.name] = ch
            by_bit[num + (0 if kind == "dac" else 16)] = ch
            regions[i] = (DmaDevice(name, ch), pipelined, base)
        elif name == "cache":
            regions[i] = (CacheDevice(cache_words, *spec["cache_pipeline"]), pipelined, base)
        else:
            regions[i] = (name, pipelined, base)
    for i, (dev, pipelined, base) in list(regions.items()):
        if not isinstance(dev, str):
            continue
        if dev == "dma_trigger":
            device = TriggerDataport(by_bit, spec["trigger_pipeline"])
        elif dev == "dma_running":
            device = RunningDataport(by_bit, spec["running_pipeline"])
        elif dev in spec["streams"]:
            latency = (AXIS_SWITCH_LATENCY * spec["stream_switches"].get(dev, 1)
                       if stream_latency is None else stream_latency)
            device = CmaccRegisters(dev, channels.get(spec["streams"][dev]), latency)
        else:
            device = Device()
            device.name = dev
        regions[i] = (device, pipelined, base)
    return (Bus(regions, max_size.bit_length() - 1, region_count, spec["miso_pipeline"]), channels)


def instruction_addresses(seq):
    """For every Instruction instance (by index), the program addresses it occupies. NOPs that
    acadia inserts for bus or DSP latency belong to the instruction after them."""
    index = {id(stp): a for a, stp in enumerate(seq._compiled_program)}
    owner = {}
    out = []
    for k, ins in enumerate(seq.Instruction.instances):
        addrs = [index[id(stp)] for stp in (ins.compiled or []) if id(stp) in index]
        out.append(addrs)
        for a in addrs:
            owner[a] = k
    nxt = None
    for a in reversed(range(len(seq._compiled_program))):
        if a in owner:
            nxt = owner[a]
        elif nxt is not None:
            out[nxt].append(a)
    return out


def emulation_input(acadia, raw_blocks):
    """The program, the bus description, each block's program addresses and the constructs
    around the blocks, from a finished dry run."""
    seq = sequencer_of(acadia)
    program = program_words(acadia)
    addrs = instruction_addresses(seq)

    def span(lo, hi):
        out = set()
        for k in range(lo, hi):
            out.update(addrs[k])
        return frozenset(out)

    blocks = []
    for raw in raw_blocks:
        extent = raw.get("instructions")
        blocks.append(span(extent[1], extent[2]) if extent else frozenset())
    constructs = {}
    for b, raw in enumerate(raw_blocks):
        for level, ctx in enumerate(raw.get("conditional", ())):
            cid = ctx.get("id")
            if cid is None:
                continue
            if cid in constructs:
                constructs[cid].first = min(constructs[cid].first, b)
                continue
            ext = ctx.get("extent", {})
            if not {"entry", "body", "body_end", "exit"} <= set(ext):
                continue
            head = span(ext["entry"], ext["body"])
            body = span(ext["body"], ext["body_end"])
            tail = span(ext["body_end"], ext["exit"])
            parent = raw["conditional"][level - 1].get("id") if level else None
            constructs[cid] = Construct(cid, ctx["kind"], level, b, head, tail, body,
                                        _deciding_branch(ctx["kind"], head, tail, program),
                                        ctx.get("speculation"), parent)
    return {"program": program, "bus": bus_spec(acadia),
            "blocks": blocks, "constructs": list(constructs.values())}


def _deciding_branch(kind, head, tail, program):
    """A test is decided by the conditional PC write among its own instructions before the body
    (the jump over or into the body); a loop or repeat_until by the last conditional PC write
    after its body (the back-branch, or the hold of an empty body)."""
    def pc_writes(addrs):
        return sorted(a for a in addrs if program[a].conditional and program[a].d1 == DEST_PC)
    if kind == "test":
        found = pc_writes(head)
        return found[0] if found else None
    found = pc_writes(tail)
    return found[-1] if found else None


def stream_switches(acadia):
    """{"module<k>_registers": number of AXI4-Stream switches between its ADC and the module}:
    one for an ADC the firmware wires straight into the stream processing path, two for one that
    goes through the ADC switch first."""
    path = acadia._firmware.config["stream_processing_path"]
    direct = {inp["channel"] for inp in path["inputs"] if inp["kind"] == "ADC"}
    return {module: 1 if int(adc[3:]) in direct else 2 for module, adc in stream_sources(acadia).items()}


def stream_sources(acadia):
    """{"module<k>_registers": "ADC<n>"}: which ADC's capture stream feeds which module."""
    out = {}
    for cfg in getattr(acadia, "_stream_configurations", []) or []:
        src = getattr(cfg, "input_source", None)
        module = getattr(cfg, "input_switch_slave", None)
        if src is None or module is None or getattr(src, "is_dac", False):
            continue
        out[f"module{module}_registers"] = f"ADC{src.num()}"
    return out


# ---------------------------------------------------------------------------------------------
# Control flow: the runtime's test / loop / repeat_until constructs
# ---------------------------------------------------------------------------------------------

@dataclass
class Construct:
    """One ``with test/loop/repeat_until`` as compiled. Addresses come from the instructions the
    construct's own call created (head: before its body, tail: after it)."""
    id: int
    kind: str                   # "test", "loop" or "repeat_until"
    level: int                  # 0 = outermost
    first: Optional[int]        # first traced block in its body (the pin / summary key)
    head: frozenset             # program addresses of its own instructions before the body
    tail: frozenset             # ... and after the body
    body: frozenset             # program addresses of the body (nested constructs included)
    branch: Optional[int]       # the instruction that decides it (None: not found)
    speculation: Optional[bool] = None
    parent: Optional[int] = None


class ControlFlow:
    """Decides every conditional instruction while the program runs.

    * A construct's deciding branch takes the user's pin if there is one, else the data.
    * A condition on an unknown value (a measurement result) is decided as if the unknown bits
      were 0, and recorded as assumed.
    * It numbers the passes of every construct, so each DMA write and trigger knows which pass
      of which enclosing construct it belongs to (``path``).
    """

    def __init__(self, constructs, count_pin=None, arm_pin=None):
        self.constructs = {c.id: c for c in constructs}
        self.by_branch = {c.branch: c for c in constructs if c.branch is not None}
        self.count_pin = count_pin              # (construct, outer path) -> passes or None
        self.arm_pin = arm_pin                  # (construct, outer path) -> body runs? or None
        self.passes = {}                        # construct id -> passes of the current execution
        self.assumed = set()                    # construct ids decided on an unknown value
        self.records = []                       # (construct id, outer path, value, source)
        self.now = None                         # the cycle being executed (set by run)
        self.first_assumed = None               # cycle of the first decision on an unknown value
        # every program address -> the constructs it belongs to (head, body or tail)
        spans = {}
        for c in constructs:
            for a in c.head | c.body | c.tail:
                spans.setdefault(a, []).append(c)
        self.spans = spans
        self._span = {c.id: c.head | c.body | c.tail for c in constructs}
        self._last = None
        self._order = sorted(constructs, key=lambda c: c.level)

    def enclosing(self, addr):
        return [c for c in self._order if addr in c.body]

    def path(self, addr, leave_out=None):
        """Pass index of every construct around ``addr`` (except ``leave_out``), outermost first
        (a test counts 0)."""
        return tuple(0 if c.kind == "test" else self.passes.get(c.id, 0)
                     for c in self.enclosing(addr) if c is not leave_out)

    def outer(self, c):
        """Pass index of every construct around ``c`` (not ``c`` itself), outermost first."""
        start = min(c.head) if c.head else (min(c.body) if c.body else None)
        return () if start is None else self.path(start, leave_out=c)

    def on_execute(self, addr):
        """Called for every executed instruction: arriving in a construct from an instruction
        outside it starts a new execution of it (a do-while ``repeat_until`` has no instruction
        before its body, so its entry is its first body instruction)."""
        last, self._last = self._last, addr
        for c in self.spans.get(addr, ()):
            if last is None or last not in self._span[c.id]:
                self.passes[c.id] = 0

    def _assume(self):
        if self.first_assumed is None:
            self.first_assumed = self.now

    def decide(self, addr, cond, ins, cond0):
        c = self.by_branch.get(addr)
        default = cond0
        if c is None:
            if cond is None:
                self._assume()
                return default
            return cond
        outer = self.outer(c)
        if c.kind == "test":
            # the branch runs the body when not taken (speculation True: it jumps over the
            # inline body) or when taken (speculation False: it jumps to the out-of-line body)
            runs_if_taken = c.speculation is False
            pin = self.arm_pin(c, outer) if self.arm_pin else None
            if pin is not None:
                self.records.append((c.id, outer, bool(pin), "pinned"))
                return bool(pin) == runs_if_taken
            value = cond if cond is not None else default
            if cond is None:
                self._assume()
                self.assumed.add(c.id)
            runs = value == runs_if_taken
            self.records.append((c.id, outer, runs, "data" if cond is not None else "assumed"))
            return value
        # loop / repeat_until: the deciding instruction is the back-branch (or the hold of an
        # empty body); taken = another pass
        done = self.passes.get(c.id, 0) + 1
        pin = self.count_pin(c, outer) if self.count_pin else None
        if pin is not None:
            again = done < max(int(pin), 1)
            source = "pinned"
        else:
            again = cond if cond is not None else default
            source = "data" if cond is not None else "assumed"
            if cond is None:
                self._assume()
                self.assumed.add(c.id)
        if again and not ins.is_hold():
            self.passes[c.id] = done
        elif not again:
            self.records.append((c.id, outer, done, source))
        return again


# ---------------------------------------------------------------------------------------------
# Running a program
# ---------------------------------------------------------------------------------------------

@dataclass
class Execution:
    played: dict                        # channel -> [Played]
    problems: list
    control: ControlFlow
    stepped: int = 0                    # cycles evaluated one by one (held waits are skipped)
    loads: dict = field(default_factory=dict)   # ("REG"|"DSP", n) -> [(bus source, value)]
    capped: bool = False                # stopped at the block limit


MAX_CYCLES = 1 << 48            # held waits are skipped, so a long wait costs nothing
MAX_STEPPED = 1_000_000         # cycles evaluated one by one: real programs need ~1000
MAX_BLOCKS = 1000               # block executions: a drawing shows no more


def run(program, bus, channels, control, max_cycles=MAX_CYCLES, pipeline_stages=1, blocks=(),
        max_stepped=MAX_STEPPED, forced=None, max_blocks=MAX_BLOCKS):
    """Run ``program`` until it halts (an unconditional hold), ``max_cycles`` or ``max_stepped``
    cycles evaluated one by one (a program that never halts) or once more than ``max_blocks``
    block executions have started; then let every
    DMA channel finish what it holds. ``blocks``: each block's program addresses, so every DMA
    write knows which execution of which block made it."""
    seq = Sequencer(program, bus, control.decide, pipeline_stages)
    seq.forced = dict(forced or {})
    problems = []
    t = 0
    halted = False
    entries = {min(addrs): b for b, addrs in enumerate(blocks) if addrs}
    member = {a: b for b, addrs in enumerate(blocks) for a in addrs}
    executions = {}
    current = {"addr": None}
    bus.path_of = lambda: control.path(current["addr"])
    stepped = started = 0
    capped = False
    try:
        while t < max_cycles and stepped < max_stepped:
            ins, addr = seq.ir
            if addr is not None and addr >= len(program):
                raise EmulationStop(f"the program counter ran past the end of the program (address {addr}):"
                                    f" the board would execute whatever follows in instruction memory")
            if addr is not None:
                bus.pc = addr
                current["addr"] = addr
                control.on_execute(addr)
                b = entries.get(addr)
                if b is not None and not (ins.is_hold() and bus.owner and bus.owner[0] == b):
                    executions[b] = executions.get(b, -1) + 1
                    bus.owner = (b, executions[b])
                    started += 1
                    if started > max_blocks:
                        capped = True
                        raise EmulationStop(f"stopped after {max_blocks:,} blocks had started:"
                                            f" a drawing shows no more")
                elif member.get(addr) is None:
                    bus.owner = None
            if seq.idle_hold and not ins.conditional:
                halted = True                   # halt(): an unconditional hold
                break
            control.now = t
            ev = seq.step(t)
            stepped += 1
            if (ev is not None and ev.get("pc", ("",))[0] == "hold" and seq.idle_hold
                    and ins.s2 == SRC_BUS_DATA):
                # the hold held in cycle t; it holds again in every cycle until the read data
                # can change, so those cycles are skipped
                nxt = bus.next_change(t)
                t = max(t + 1, min(nxt, max_cycles)) if nxt is not None else max_cycles
                continue
            t += 1
    except EmulationStop as stop:
        problems.append(str(stop))
    if not halted and stepped >= max_stepped:
        problems.append(f"stopped after evaluating {max_stepped:,} cycles one by one: the program did"
                        f" not halt, it may run for ever")
    elif not halted and t >= max_cycles:
        problems.append(f"stopped at cycle {max_cycles:,}: the program waits for ever")
    for ch in channels.values():
        ch.advance(t + 1)
        horizon = t + 1
        while ch.run and ch.lm1 is not None and horizon < t + (1 << 34):
            horizon = ch.c + ch.lm1 + 2
            ch.advance(horizon)
        problems += ch.problems
    problems = seq.problems + problems
    return Execution({n: list(ch.played) for n, ch in channels.items()}, problems, control,
                     stepped=stepped, capped=capped, loads=seq.loads)


# ---------------------------------------------------------------------------------------------
# From an execution to the trace's placements
# ---------------------------------------------------------------------------------------------

KIND_NAMES = {0: "ARB_CONT", 1: "ARB", 2: "CONST_CONT", 3: "DWELL"}


def _push_commands(emu, trace):
    """Each block's compiled commands, matched to the instructions that push them: the k-th
    push to a channel's DMA in a block's instructions is the k-th compiled command for that
    channel (acadia emits one bus write per command, in order)."""
    program = emu["program"]
    spec = emu["bus"]["devices"]
    max_size = 1
    while max_size < max(size for _n, size, _p, _a in spec):
        max_size <<= 1
    low = max_size.bit_length() - 1
    region_count = 1
    while region_count < len(spec):
        region_count <<= 1
    dma_of_region = {}
    for i, (name, _s, _p, _a) in enumerate(spec):
        if name.endswith("_dma") and name[:3] in ("dac", "adc"):
            dma_of_region[i] = f"{name[:3].upper()}{int(name[3:-4])}"
    out = {}
    for b, addrs in enumerate(emu["blocks"]):
        pushes = {}
        for a in sorted(addrs):
            ins = program[a]
            if {ins.d1, ins.d2} != {DEST_BUS_ADDR, DEST_BUS_DATA}:
                continue
            addr_imm = ins.imm1 if ins.d1 == DEST_BUS_ADDR and ins.s1 == SRC_IMM else (
                ins.imm2 if ins.d2 == DEST_BUS_ADDR and ins.s2 == SRC_IMM else None)
            if addr_imm is None:
                continue
            ch = dma_of_region.get((addr_imm >> low) & (region_count - 1))
            if ch is not None and not addr_imm & 4:
                pushes.setdefault(ch, []).append(a)
        if b >= len(trace.blocks):
            continue
        compiled = {}
        for c in trace.blocks[b].commands:
            compiled.setdefault(c.channel, []).append(c)
        for ch, ads in pushes.items():
            cmds = compiled.get(ch, [])
            if len(cmds) == len(ads):
                for a, c in zip(ads, cmds):
                    out[a] = c
    return out


def lay_out(trace, max_cycles=MAX_CYCLES):
    """Run the program for the selected point and fill ``trace.placements`` (and the control
    flow state) from what the DMA channels played."""
    from dataclasses import replace
    from .tracing import Command, Placement

    emu = trace.emu
    bus, channels = build_bus(emu["bus"], dict(trace.point_cache or {}))
    forced = {}
    for name, value in (trace.register_overrides or {}).items():
        m = re.fullmatch(r"(REG|DSP)(\d+)", name)
        if m and value is not None:
            # a length is pinned in cycles; the register holds length - 1 where the command
            # is encoded that way
            offset = max((c.length_offset for c in trace.static_commands if c.symbolic == name), default=0)
            forced[(m[1], int(m[2]))] = (int(value) - offset) & MASK32

    def pin(pins, c, outer):
        if not pins:
            return None
        for key in ((c.first, c.level, outer), (c.first, c.level), c.first):
            if key in pins and pins[key] is not None:
                return pins[key]
        return None
    control = ControlFlow(emu["constructs"],
                          lambda c, outer: pin(trace.loop_counts, c, outer),
                          lambda c, outer: pin(trace.path_choices, c, outer))
    ex = run(emu["program"], bus, channels, control, max_cycles=max_cycles, blocks=emu["blocks"],
             forced=forced)
    control.count_pin = control.arm_pin = None    # they hold the trace; the run is kept with it
    trace.last_run = ex
    trace.problems = list(ex.problems)
    trace.capped = ex.capped
    _record_registers(trace, ex)

    identity = emu.get("_push_commands")
    if identity is None:
        identity = emu["_push_commands"] = _push_commands(emu, trace)
    nums = trace.channel_nums or {}
    played_all = [(name, p) for name, ps in ex.played.items() for p in ps]
    origin = min((p.start for _n, p in played_all), default=0)
    groups = {}
    for name, p in played_all:
        groups.setdefault(p.descriptor.owner, []).append((name, p))
    placements = []
    unresolved = 0
    for owner, items in groups.items():
        items.sort(key=lambda np_: (np_[1].start, np_[0]))
        commands = []
        cursor = {}
        for name, p in items:
            d = p.descriptor
            compiled = identity.get(d.push_addr)
            kind = KIND_NAMES[d.ctype]
            address = pulse = io_name = None
            if d.ctype == 1 and _known(d.word):
                address = d.word >> 16
                io_name, pulse = (trace.addr_names or {}).get((nums.get(name), address), (None, None))
            elif d.ctype in (0, 2) and name in cursor:
                address, io_name, pulse = cursor[name]
            if d.ctype in (0, 1):
                cursor[name] = (address, io_name, pulse)
            base = compiled if compiled is not None else Command(channel=name, kind=kind, start=0, length=0)
            if not base.symbolic:
                resolution = base.resolution
            elif d.length is None:
                resolution = "unknown"
            elif re.fullmatch(r"(REG|DSP)\d+", base.symbolic) and base.symbolic in (trace.register_overrides or {}):
                resolution = "override"
            else:
                resolution = "cache"
            commands.append(replace(base, channel=name, kind=kind, start=p.start - origin, length=p.length,
                                    resolution=resolution,
                                    pulse=pulse if pulse is not None else base.pulse,
                                    io_name=io_name if io_name is not None else base.io_name,
                                    address=address if address is not None else base.address))
            if d.length is None:
                unresolved += 1
        if owner is None:
            b, path = -1, ()
            block = None
        else:
            b = owner[0]
            block = trace.blocks[b] if 0 <= b < len(trace.blocks) else None
            path = items[0][1].descriptor.path
        start = min(c.start for c in commands)
        stop = max(c.start + c.length for c in commands)
        placements.append(Placement(
            index=b, iteration=path[-1] if path else 0, start=start, length=stop - start,
            trigger=block.trigger if block else True, blocking=block.blocking if block else False,
            conditional=block.conditional if block else (), commands=commands, path=tuple(path)))
    placements.sort(key=lambda p: (p.start, p.index))
    for i, p in enumerate(placements):
        if p.blocking and i + 1 < len(placements):
            p.gap_after = max(0, placements[i + 1].start - p.stop)
            p.gap_breakdown = {"total": p.gap_after}
    trace.placements = placements
    trace.unresolved = unresolved
    _record_flow(trace, control, origin)
    return trace


def _record_registers(trace, ex):
    """``trace.registers`` / ``register_cycles`` from what each register
    and DSP input was loaded with from the bus in this run: ``cache[w]`` for one cache word,
    ``cache[pointer]`` for several, else the device it was read from."""
    registers, cycles = {}, {}
    for (kind, n), loads in sorted(ex.loads.items()):
        name = f"{kind}{n}"
        origins = {o for o, _v in loads if o is not None}
        words = {w for dev, w in origins if dev == "cache"}
        devices = sorted({dev for dev, _w in origins if dev != "cache"})
        parts, word = [], None
        if len(words) == 1 and None not in words:
            word = next(iter(words))
            parts.append(f"cache[{word}]")
        elif words:
            parts.append("cache[pointer]")
        parts += devices
        registers[name] = {"source": " / ".join(parts), "cache_word": word}
        last = loads[-1][1]
        if last is not None:
            cycles[name] = last
    trace.registers = registers
    trace.register_cycles = cycles


def _record_flow(trace, control, origin):
    """flow_state / repeat_counts / assumed_paths for the control-flow panel and the tabs, and
    ``executions``: per construct key, (passes of the constructs around it, value) of each
    execution in program order."""
    by_id = control.constructs
    state, executions = {}, {}
    for cid, outer, value, source in control.records:
        c = by_id[cid]
        key = (c.first, c.level)
        executions.setdefault(key, []).append((outer, value))
        entry = state.get(key)
        field_ = "taken" if c.kind == "test" else "count"
        if entry is None:
            state[key] = {field_: value, "source": source}
        elif entry.get(field_) != value:
            entry[field_] = None                  # differs between executions
    trace.executions = executions
    trace.flow_state = state
    trace.repeat_counts = {c.first: state[(c.first, c.level)]["count"]
                           for c in by_id.values()
                           if c.kind == "repeat_until" and (c.first, c.level) in state}
    trace.assumed_paths = {by_id[cid].first for cid in control.assumed}
    # everything that starts after the first decision on a measured value is drawn on an
    # assumed path (cycles of the drawing)
    trace.assumed_from = (None if control.first_assumed is None
                          else control.first_assumed - origin)
