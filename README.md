# CAP3D-Viz

I wanted to see which wires crossed above each other in a chip layout. CAP3D-Viz reads the geometry, lets you inspect individual conductors and shows what sits underneath a selected layer.

![Rotating the metal layers of the included chip example](demo/preview.gif)

**[Run the 3D viewer](demo/README.md) · [Inspect the source geometry](examples/)**

[PyPI](https://pypi.org/project/cap3d-viz/) · [DOI](https://doi.org/10.5281/zenodo.16406690) · [Installation guide](docs/installation.md)

## Parsing 10,000 blocks

The bundled example took a median of 0.141 seconds to stream on one Linux x86-64 machine with Python 3.11.14. I measured five reads after one warmup. Rendering is excluded. [Repeat the benchmark](demo/scripts/benchmark.py).

## Installation

### From PyPI (Recommended)

**🎉 CAP3D-Viz is now available on PyPI!**

```bash
pip install cap3d-viz
```

### Development Installation

```bash
git clone https://github.com/andykofman/CAP3D-Viz.git
cd CAP3D-Viz
pip install -e '.[dev]'
```

### Dependencies

- Python ≥3.8
- NumPy ≥1.19.0
- Plotly ≥5.0.0
- Matplotlib ≥3.3.0

## Quick Start

### Basic Usage

```python
from cap3d_viz import load_and_visualize

# Load and visualize a CAP3D file
fig = load_and_visualize("examples/0_0_0_34_107_MET1.cap3d")
fig.show()
```

### Advanced Usage

```python
from cap3d_viz import OptimizedCap3DVisualizer

# Create visualizer with custom settings
visualizer = OptimizedCap3DVisualizer(max_blocks_display=50000)
visualizer.load_data("examples/large_test_10k.cap3d")

# Create interactive visualization
fig = visualizer.create_optimized_visualization(
    show_mediums=True,
    show_conductors=True,
    show_polys=True,
    use_batched_rendering=True,  # For large datasets
    z_slice=5.0,                 # Cross-section view
    opacity_mediums=0.3,
    opacity_conductors=0.9
)

fig.show()
```

### Performance-Optimized Parsing

```python
from cap3d_viz import StreamingCap3DParser

# Parse large files efficiently
parser = StreamingCap3DParser("examples/large_test_10k.cap3d")
data = parser.parse_complete()

print(f"Parsed {len(data.blocks)} blocks")
print(f"Found {len(data.poly_elements)} polygonal elements")
print(f"Layers: {len(data.layers)}")
```

## CAP3D File Format Support

CAP3D-Viz provides comprehensive support for all CAP3D elements:

### Structural Elements

- **`<block>`**: 3D rectangular volumes with basepoint and vectors
- **`<poly>`**: Complex polygonal elements with custom 2D coordinates
- **`<medium>`/`<conductor>`**: Material sections with dielectric properties

### Advanced Elements

- **`<layer>`**: IC layer definitions (interconnect, via, metal, poly, contact)
- **`<window>`**: Simulation boundary definitions
- **`<task>`**: Capacitance calculation targets
- **`<coord>`**: 2D coordinate data for polygonal shapes

### Example CAP3D Block

```xml
<block>
    name block1
    basepoint(-2, -2, 0)    <!-- Starting corner -->
    v1(4, 0, 0)             <!-- Edge vector 1 -->
    v2(0, 4, 0)             <!-- Edge vector 2 -->
    hvector(0, 0, 0.3)      <!-- Height/thickness -->
</block>
```

## Visualization Features

### Interactive 3D Controls

- **Mouse Controls**: Rotate, zoom, pan with intuitive interaction
- **Component Toggling**: Show/hide mediums, conductors, polygons independently
- **Layer Filtering**: Focus on specific IC layers with professional colors
- **Z-Slice Views**: Cross-sectional visualization at any height
- **Real-time Statistics**: Block counts, volume analysis, dimensional info

### Professional IC Design

- **Industry-Standard Colors**: Metal, via, poly, contact layer visualization
- **Level of Detail (LOD)**: Intelligent prioritization for large datasets
- **Batch Rendering**: Optimized trace grouping for smooth interaction
- **Export Options**: Save visualizations as interactive HTML files

## Architecture

CAP3D-Viz uses a modular architecture for optimal performance and maintainability:

```
cap3d_viz/
├── data_models.py      # Core data structures (Block, Layer, etc.)
├── parser.py          # State-machine parser with streaming support
├── visualizer.py      # 3D visualization engine with caching
├── utils.py           # Convenience functions and utilities
└── __init__.py        # Main package interface
```

### State-Machine Parser

- **Context-Aware**: Only checks relevant conditions per parsing state
- **Dispatch Tables**: Direct function mapping eliminates conditional chains
- **Streaming Architecture**: Memory-efficient line-by-line processing
- **Pre-compiled Patterns**: Cached operations for maximum speed

## Scientific Applications

CAP3D-Viz is designed for researchers and engineers working with:

- **Integrated Circuit Design**: Visualization of IC layouts and parasitic structures
- **Capacitance Analysis**: 3D exploration of capacitive coupling effects
- **EDA Tool Integration**: Workflow enhancement for design automation
- **Research Publications**: High-quality figures for academic papers
- **Design Verification**: Visual validation of 3D geometry structures

## Documentation

- **API Reference**: [https://cap3d-viz.readthedocs.io/](https://cap3d-viz.readthedocs.io/)
- [Example files](examples/)
- **Examples**: [examples/](examples/)
- **Performance Guide**: [docs/performance.md](docs/performance.md)

## Testing

Run the test suite to verify installation:

```bash
# Install development dependencies
pip install -e '.[dev]'

# Run all tests
pytest

# Run with coverage
pytest --cov=cap3d_viz

# Run performance benchmarks
python demo/scripts/benchmark.py
```

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
git clone https://github.com/andykofman/CAP3D-Viz.git
cd CAP3D-Viz
pip install -e '.[dev]'
```

### Running Tests

```bash
pytest tests/
black cap3d_viz/
flake8 cap3d_viz/
mypy cap3d_viz/
```

## 📄 Citation

If you use CAP3D-Viz in your research, please cite:

```bibtex
@software{cap3d_viz_2025,
  author    = {Ahmed Ali},
  title     = {{CAP3D-Viz}: High-Performance {3D} Visualization for {CAP3D} Files},
  version   = {1.0.0},
  date      = {2025-07-24},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.16406690},
  url       = {https://doi.org/10.5281/zenodo.16406690},
  repository= {https://github.com/andykofman/CAP3D-Viz},
  type      = {software}
}

```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **RWCap Development Team**: For the CAP3D file format specification

## Support

- **Issues**: [GitHub Issues](https://github.com/andykofman/CAP3D-Viz/issues)

---

*CAP3D-Viz: Advancing 3D visualization for integrated circuit design and capacitance analysis.*
