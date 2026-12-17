# Local generation studio

Use Node.js 22.12 or newer and run `npm ci` in this directory. `npm run dev` starts the local Vite development server and proxies API requests to port 8000 on loopback. `npm run build` type-checks the studio and creates `dist/`, which FastAPI serves directly during demos.

The studio reads classes and output dimensions from the installed generator, submits the selected class and seed, and displays a downloadable PNG. All runtime assets are local.
