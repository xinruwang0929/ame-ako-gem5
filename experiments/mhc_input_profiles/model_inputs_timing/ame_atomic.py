"""Run one RISC-V SE workload on a legacy Atomic SE topology with ROI profiling."""
import argparse

import m5
from m5.objects import (
    AddrRange, Process, RiscvAtomicSimpleCPU, SimpleMemory,
    Root, SEWorkload, SrcClockDomain, System, SystemXBar, VoltageDomain,
)

parser = argparse.ArgumentParser()
parser.add_argument("--roi", action="store_true")
parser.add_argument("elf")
parser.add_argument("guest_args", nargs=argparse.REMAINDER)
args = parser.parse_args()

system = System()
system.clk_domain = SrcClockDomain(clock="1GHz", voltage_domain=VoltageDomain())
system.mem_mode = "atomic"
system.mem_ranges = [AddrRange("64MiB")]
system.cache_line_size = 64
system.cpu = RiscvAtomicSimpleCPU()
system.membus = SystemXBar()
system.cpu.icache_port = system.membus.cpu_side_ports
system.cpu.dcache_port = system.membus.cpu_side_ports
system.system_port = system.membus.cpu_side_ports
system.memory = SimpleMemory(range=system.mem_ranges[0], latency="20ns")
system.memory.port = system.membus.mem_side_ports
system.workload = SEWorkload.init_compatible(args.elf)
system.cpu.workload = Process(cmd=[args.elf, *args.guest_args])
system.cpu.createInterruptController()
system.cpu.createThreads()
isa = system.cpu.isa[0]
isa.riscv_profile = "RVI20U64"
isa.extra_extensions = ["M", "F", "D", "Zcd", "Zicsr", "Zifencei"]
system.exit_on_work_items = args.roi
root = Root(full_system=False, system=system)
m5.instantiate()

if args.roi:
    begin = m5.simulate()
    if begin.getCause() != "workbegin":
        raise RuntimeError(f"Expected workbegin, got {begin.getCause()}")
m5.stats.reset()
start = m5.curTick()
end = m5.simulate()
ticks = m5.curTick() - start
if args.roi and end.getCause() != "workend":
    raise RuntimeError(f"Expected workend, got {end.getCause()}")
m5.stats.dump()
print(f"PROFILE_TICKS={ticks}", flush=True)
if args.roi:
    end = m5.simulate()
if end.getCause() not in ("exiting with last active thread context", "m5_exit instruction encountered"):
    raise RuntimeError(f"Unexpected simulation exit: {end.getCause()}")
raise SystemExit(end.getCode())


