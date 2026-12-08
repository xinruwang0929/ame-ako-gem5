"""Run one RISC-V SE workload on a fixed timing/cache/DRAM topology."""
import argparse

import m5
from m5.objects import (
    AddrRange, Cache, DDR3_1600_8x8, MemCtrl, Process, RiscvTimingSimpleCPU,
    Root, SEWorkload, SrcClockDomain, System, SystemXBar, VoltageDomain,
)

parser = argparse.ArgumentParser()
parser.add_argument("--roi", action="store_true")
parser.add_argument("elf")
parser.add_argument("guest_args", nargs=argparse.REMAINDER)
args = parser.parse_args()

system = System()
system.clk_domain = SrcClockDomain(clock="1GHz", voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("4GiB")]
system.cache_line_size = 64
system.cpu = RiscvTimingSimpleCPU()
system.membus = SystemXBar()
system.system_port = system.membus.cpu_side_ports
for name in ("icache", "dcache"):
    cache = Cache(size="32KiB", assoc=4, tag_latency=2, data_latency=2,
                  response_latency=2, mshrs=8, tgts_per_mshr=16)
    setattr(system.cpu, name, cache)
    setattr(system.cpu, name + "_port", cache.cpu_side)
    cache.mem_side = system.membus.cpu_side_ports
system.mem_ctrl = MemCtrl(dram=DDR3_1600_8x8(range=system.mem_ranges[0]))
system.mem_ctrl.port = system.membus.mem_side_ports
system.workload = SEWorkload.init_compatible(args.elf)
system.cpu.workload = Process(cmd=[args.elf, *args.guest_args])
system.cpu.createInterruptController()
system.cpu.createThreads()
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


