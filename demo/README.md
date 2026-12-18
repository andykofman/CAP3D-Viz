# CAP3D-Viz · Interactive demo

Original development in this repository: July–August 2025. Browser edition: December 2026.

I wanted to see which wires crossed above each other in a chip layout. CAP3D-Viz reads the geometry, lets you inspect individual conductors and shows what sits underneath a selected layer.

From the repository root with Node.js 22.12+ and npm:

```sh
cd demo
npm ci
npm run dev
```

Open the local URL printed by Astro. To test the static build, run `npm run build` followed by `npm run preview`. Serve the build at the site root. The bundled examples need no Python process at runtime.

Start with Layers, then select Crossings and Show the gap. Choose 10,000 blocks to inspect the larger example. The browser uses precomputed geometry from this repository. The Python parser is independent of the viewer.

From the repository root, after installing the Python project, run:

```sh
python demo/scripts/export-cap3d.py .
python demo/scripts/benchmark.py
```

The exporter verifies 29 and 10,000 axis-aligned blocks in the two examples. The benchmark measures streaming parsing only, with one warmup followed by five timed reads. It excludes mesh construction, the browser and rendering.

## Source

The page lives in [src/pages/index.astro](src/pages/index.astro), with the interaction code in [src/components](src/components/) and data in [src/lib](src/lib/). Font licenses are included in [public/type](public/type/).
