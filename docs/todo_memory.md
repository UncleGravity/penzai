# Memory TODO

This document records the KR260 memory constraints, the high-memory experiment,
and the work required to increase the production accelerator heap.

## Terminology

- **CMA reservation** is memory reserved by Linux for physically contiguous DMA
  allocations.
- **Penzai heap** is the single XRT buffer allocated by `penzaid` from CMA.
- The heap must be smaller than CMA so Linux and device drivers retain some DMA
  headroom.

The current setup reserves 1536 MiB of CMA and gives 1500 MiB to `penzaid`. The
larger experiment reserved 1920 MiB of CMA and gave 1880 MiB to `penzaid`.

## Physical memory layout

The K26 has 4 GiB of DDR, but it is exposed as two non-contiguous physical
banks:

| Bank | Physical range | Size | Current use |
| --- | --- | ---: | --- |
| Low DDR | `0x000000000..0x07fffffff` | 2 GiB | Kernel, boot data, low-address DMA, and current CMA |
| High DDR | `0x800000000..0x87fffffff` | 2 GiB | General Linux memory |

A single XRT buffer cannot cross the gap between these banks. The current
`penzaid` allocator creates one XRT buffer, so its practical ceiling is the
largest contiguous allocation available in either bank, not the sum of both
banks.

The low bank cannot safely provide 1920 MiB of CMA. After fixed reservations it
contains about 2047 MiB of system RAM, so a 1920 MiB reservation would leave
only about 127 MiB for the kernel, initramfs, page tables, SWIOTLB, and other
non-movable low-address allocations. Those allocations also split the bank, so
there is no suitable contiguous 1920 MiB interval under the current boot
layout.

## Current production configuration

The qualified configuration is:

- Kernel command line: `cma=1536M`
- CMA location: low DDR
- Default `penzaid` heap: 1500 MiB
- Normal `xmutil` bitstream loading: supported
- Qualified model heaps: 768 MiB for 1.7B, 1280 MiB for 4B, and 1392 MiB for
  8B Q1

This arrangement is reliable because both the FPGA programming path and XRT
can access the low CMA pool. Linux also tends to leave that pool available while
using high DDR for ordinary movable pages.

## High-CMA experiment

A one-shot, watchdog-protected boot tested the following configuration without
changing the persistent boot files:

- 1920 MiB CMA at `0x800000000..0x877ffffff`
- 1880 MiB XRT heap at
  `0x802000000..0x8777fffff`
- Full mapping, device sync, and verification of all 481,280 4 KiB pages
- Bonsai 8B Q1 inference with a 4096-token context allocation
- Eight CPU/FPGA winner-token matches
- Maximum winner-logit error: `0.037329`

This proves that ZOCL, the engine registers, and all seven 40-bit FPGA AXI
masters can use high DDR correctly.

The 1880 MiB allocation was reclaim-sensitive. Linux had reused part of the CMA
pool for page cache, causing an initial allocation failure. Dropping caches and
allocating the heap immediately succeeded. A production service should reserve
the heap early during boot and use a bounded retry rather than depend on a
manual cache flush.

## Why high CMA is not production-ready

Normal Linux-side bitstream loading cannot use the high CMA pool:

1. AMD `libdfx` expects a DMA heap named `/dev/dma_heap/reserved`.
2. Pointing that name at high CMA allowed allocation, but FPGA manager failed
   because its PCAP DMA path could not map the high-address 7.8 MiB bitstream
   buffer through SWIOTLB.
3. A test with the scatter-gather system heap reached FPGA manager but PCAP
   rejected the image write.
4. A second low CMA area can be declared in the device tree, but this kernel's
   CMA dma-heap driver exports only the default CMA area. It therefore cannot
   expose a low `reserved` heap while leaving high CMA as the XRT default.

The accelerator works after the bitstream is loaded; the limitation is the
Linux FPGA-programming path, not FPGA access to high DDR.

## Recommended production path

Use the fixed production image as part of the boot sequence:

1. Program the qualified Penzai bitstream in U-Boot before Linux starts.
2. Boot Linux with the 1920 MiB high CMA reservation.
3. Apply a ZOCL-only device-tree overlay with no `firmware-name`, so Linux
   attaches XRT without reprogramming the FPGA.
4. Start `penzaid` early and allocate an 1880 MiB heap before ordinary services
   populate CMA.
5. Retry allocation a small, bounded number of times and fail closed if the
   physical address is outside high DDR.

This path matches the desired appliance behavior: the production bitstream and
daemon are available automatically after boot. Runtime bitstream switching
would remain unsupported in this mode.

## Alternative kernel path

If runtime `xmutil` reprogramming is required, patch or upgrade the kernel DMA
stack so it can expose multiple CMA dma-heaps:

- A small low-address heap named `reserved` for `libdfx` and FPGA manager.
- The 1920 MiB high CMA pool as the default allocation area for ZOCL.

This requires a kernel build and qualification of bitstream load/unload,
high-address XRT allocation, boot peripherals, and failure recovery. Merely
adding a second CMA node to the device tree is insufficient with the installed
kernel.

## Longer-term capacity

The 1920/1880 configuration supports 8B Q1 with context 4096, but it cannot fit
8B Q2 with the same context. That workload needs approximately 2805 MiB for its
resident image and KV state.

Using more than one physical bank requires architectural work:

- Allocate multiple XRT buffers or import separate physical pools.
- Place model tensors across pools without allowing any tensor to cross a bank
  boundary.
- Keep each KV arena contiguous.
- Pass absolute physical addresses for every model region to the engine.
- Add ownership, cleanup, OOM, and recovery tests for partial allocation.

## Work items

- [ ] Build a guarded U-Boot proof that loads the exact qualified bitstream
  before Linux and automatically falls back to the current boot path.
- [ ] Add the high-CMA device-tree configuration without a `cma=` command-line
  override.
- [ ] Add the minimal ZOCL-only overlay for an already-programmed FPGA.
- [ ] Start `penzaid` before nonessential services and add bounded XRT heap
  allocation retry.
- [ ] Record and validate the XRT heap physical range at daemon startup.
- [ ] Repeat the 1880 MiB memory canary after cold boot and repeated reboot.
- [ ] Re-run 1.7B, 4B, and 8B Q1/Q2 model qualification at the new heap size.
- [ ] Run thermal, peripheral, network, storage, and repeated reboot soak tests.
- [ ] Decide whether runtime bitstream switching justifies a kernel multi-CMA
  dma-heap patch.
- [ ] Treat multi-buffer model residency as a separate project for 8B Q2 and
  future models larger than one DDR bank.

Until these gates pass, keep `cma=1536M` and the 1500 MiB development heap as
the default configuration.
