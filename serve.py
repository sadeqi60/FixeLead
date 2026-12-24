#!/usr/bin/env python3
"""
Multi-threaded local HTTP server for FixelLead.
Serves binary cache/model assets via /asset/<filename> with non-downloadable MIME type
so Windows download managers (IDM/FDM) and antivirus HTTP filters never hijack .bin fetches,
while also supporting direct static file paths.
"""
import functools
import http.server
import mimetypes
import os
import sys

mimetypes.add_type("application/wasm", ".wasm")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT_DIR, "fixel_dbs_app", "cache")
MODELS_DIR = os.path.join(ROOT_DIR, "fixel_dbs_app", "models")


class FixelLeadHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".mjs": "application/javascript",
        ".js": "application/javascript",
        ".bin": "application/x-cerebelfixel-buffer",
        ".onnx": "application/x-cerebelfixel-buffer",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        # Cross-origin isolation lets the browser run SynthMorph on several CPU threads
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

    def do_GET(self):
        # Clean extension-less asset endpoint: /asset/atlas_meshes -> serves atlas_meshes.bin
        # Prevents browser download managers (IDM, FDM, etc.) from hijacking .bin/.onnx URLs!
        path_only = self.path.split("?", 1)[0]
        if path_only.startswith("/asset/"):
            name = os.path.basename(path_only[len("/asset/"):])
            candidates = [
                os.path.join(CACHE_DIR, name),
                os.path.join(CACHE_DIR, name + ".bin"),
                os.path.join(MODELS_DIR, name),
                os.path.join(MODELS_DIR, name + ".onnx"),
            ]
            target = next((p for p in candidates if os.path.isfile(p)), None)
            if not target:
                self.send_error(404, f"Asset not found: {name}")
                return
            try:
                with open(target, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-cerebelfixel-buffer")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            return

        try:
            super().do_GET()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    handler = functools.partial(FixelLeadHandler, directory=ROOT_DIR)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"FixelLead running at http://127.0.0.1:{port}/index.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
