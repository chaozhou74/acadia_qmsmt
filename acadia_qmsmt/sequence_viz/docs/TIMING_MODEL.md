# Timing model

The layout runs the assembled program on a register-level model of the sequencer, its bus and
the DMA channels (`emulator.py`), cycle by cycle, and draws what each DMA channel played. There
are no timing constants: every delay is a register in the gateware, and the settings that
differ between boards come from the firmware configuration of the board in use. Times are
sequencer cycles (5 ns at 200 MHz).

Sources: `acadia/logic/src/acadia_sequencer.vhd`, `acadia_dma.vhd`,
`acadia_stream_complex32_macc.vhd`, the bus decoder and dataports that `pyacadia/acadia/hdl.py`
generates, `acadia._firmware` (bus map, pipeline flags, `dma_fifo_latency`, `dma_fifo_depth`),
and UG579 (DSP48E2) / UG974 (`xpm_fifo_sync`).

## Sequencer (`Sequencer`)

- Registers as in the VHDL processes: `pc`, `pc_wr`, the `instruction_p` fetch stages (1 in
  the standard configuration), the instruction register, the bus master registers, `mask`, the
  return stack and its registered output, eight registers, and the DSP slices with their input
  registers.
- A taken branch refills the fetch pipeline: the target executes 3 cycles later than the next
  instruction would have (PC register, one-cycle instruction memory read, one fetch stage).
- A hold re-executes from the instruction register while its condition holds. Idle cycles of
  a hold are skipped until the bus read data can change, so long waits cost nothing.
- `push_return` pushes `pc - 1`; a return pops the registered stack output. A skipped
  `test(speculation=False)` arm pops an empty stack (0) and restarts the program at address 0,
  as the board does (KI_004).
- DSP output follows UG579 with `PREG = 1`: `cfg` bits 16:15 = `11` is a one-cycle CEP pulse,
  `01` holds CEP high, bit 14 resets P. `DSP.load` is a CEP pulse in mode `AB`.

## Bus

- Devices sit in equal power-of-two regions in the decoder's order. A pipelined device sees
  its request one cycle late; the decoder's read register (`decoder_pipeline_miso`) delays
  read data by one cycle.
- A `BusDataport` with `pipeline: N` adds N register stages (trigger and running dataports).
- The cache is a synchronous memory with its input and output port registers.

## DMA channel (`DmaChannel`, acadia_dma.vhd)

- Descriptor FIFO: `xpm_fifo_sync` in first-word-fall-through mode. A write is at the output
  `dma_fifo_latency` cycles after it reaches the DMA (3 in the standard configuration). It
  holds `DESCRIPTOR_FIFO_DEPTH + 2` words (UG974); a write to a full FIFO is lost.
- `fifo_rd = trig & !running | done & running`. A descriptor loads on `trig & !running` (also
  from an empty FIFO: the hardware replays the last descriptor's fields) or on `done & !empty`,
  so a playing channel continues without a trigger. `running` is set by a trigger and cleared
  on `done & empty`.
- The output and the status word are each registered once. Status bits: 0 running, 1 empty,
  2 full, 3 almost empty, 4 almost full. Full and almost full count the two output-stage words
  too: full at `DESCRIPTOR_FIFO_DEPTH + 2` words, almost full one below (measured on teak).
- The CMACC's capture stream passes one AXI4-Stream switch (2 cycles, PG085) when the firmware
  wires its ADC straight into the stream processing path, two when it goes through the ADC
  switch (measured on teak: 2 and 4 cycles).

## CMACC (`CmaccRegisters`)

- Only the done bit (bit 18 of address 2) is known: set at the edge on the capture's last
  sample (input register, product register, done register), read through its registered
  read port, cleared by writing bit 18 = 0. Accumulated values are measurement results:
  unknown.
- The AXIS switches between the ADC DMA and the module are Xilinx IP, not acadia HDL; their
  latency is `AXIS_SWITCH_LATENCY` per switch on the path (`stream_switches`).

## What cannot be known off-hardware

- A value read from a measurement is unknown. A branch on it is decided as if the unknown
  bits were 0 and reported as assumed; everything after the first such decision is drawn on
  that assumption. Pins (`path_choices`, `loop_counts`, `register_overrides`) decide it
  instead.
- A DMA command word or length from an unknown value is drawn as unknown.
- A program that never halts stops after `MAX_STEPPED` cycles evaluated one by one, and any
  layout stops after `MAX_BLOCKS` block executions; both are reported in `trace.problems`.

## Not modelled

- The DAC and ADC paths add a fixed latency that is the same for every channel; it cancels in
  every interval.
- The ~1.5 ns channel-to-channel spread on the loopback is cable and analog difference.

## Checking it

`validation/timing_validation.py --revalidate` re-traces every archived loopback case against
its measured run. The loopback measures intervals, so it fixes sums of delays (for a block
boundary: status path + instructions + trigger path), not each register separately. A
gateware or firmware-configuration change shows up as whole-cycle errors at the boundaries it
affects.
