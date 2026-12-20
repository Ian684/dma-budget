<!-- banner:start -->
<p align="center"><img src="docs/images/banner.png" alt="dma-budget" width="100%"></p>
<!-- banner:end -->

# dma-budget

`dma-budget` is a zero-dependency Python CLI for modeling Host↔FPGA AXI4/DMA transfers, 4KB boundary splits, scatter-gather descriptor overhead, cache flush/invalidate costs, and ping-pong compute/transfer overlap on Zynq/Artix/ECP5/iCE40 targets.

### Quick start

```sh
git clone https://github.com/Ian684/dma-budget.git
cd dma-budget

python -m dma_budget analyze examples/cnn_dma_pynq_z2.json --target pynq-z2
python -m dma_budget sweep examples/cnn_dma_pynq_z2.json --tiles 64,128,256,512,1024 --bursts 16,64,256
python -m dma_budget analyze examples/stream_burst.json --target xc7z020 --format md
```

## Development

Requires Python 3.10+; zero external dependencies.

```sh
python -m unittest discover -s tests -v
python -m compileall -q dma_budget tests
```

## License

Copyright © 2026 Ian684. Licensed under the MIT License; see [LICENSE](LICENSE).
