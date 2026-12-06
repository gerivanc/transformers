/*
 * Transformers Interactive Neural Network Visualizer — Service Worker (PWA) · gerivan.me brand standard
 * Copyright © 2025-2026 Gerivan Costa dos Santos · MIT License
 * GitHub: https://github.com/gerivanc/transformers
 *
 * - Makes the site installable and lets it open offline after the first visit.
 * - Only same-origin GET requests are handled; the site has no third-party
 *   requests (fonts and libraries are self-hosted).
 * - Pages: network first (fresh content), falling back to the cache offline.
 *   Static assets: cache first.
 */
'use strict';

const CACHE_VERSION = 'transformers-brand-1';
const ASSETS = [
    "/",
    "/index-pt.html",
    "/index.html",
    "/neural-pt.html",
    "/neural-specifications-pt.html",
    "/neural-specifications.html",
    "/neural.html",
    "/transformers-pt.html",
    "/transformers-specifications-pt.html",
    "/transformers-specifications.html",
    "/transformers.html",
    "/assets/brand/brand-prefs.js?v=1",
    "/assets/brand/brand.css?v=1",
    "/assets/brand/brand.js?v=1",
    "/assets/brand/fonts/OFL-AtkinsonHyperlegible.txt",
    "/assets/brand/fonts/OFL-JetBrainsMono.txt",
    "/assets/brand/fonts/OFL-Orbitron.txt",
    "/assets/brand/fonts/atkinson-hyperlegible-latin-400-italic.woff2",
    "/assets/brand/fonts/atkinson-hyperlegible-latin-400-normal.woff2",
    "/assets/brand/fonts/atkinson-hyperlegible-latin-700-italic.woff2",
    "/assets/brand/fonts/atkinson-hyperlegible-latin-700-normal.woff2",
    "/assets/brand/fonts/jetbrains-mono-latin-400-normal.woff2",
    "/assets/brand/fonts/jetbrains-mono-latin-700-normal.woff2",
    "/assets/brand/fonts/orbitron-latin-500-normal.woff2",
    "/assets/brand/fonts/orbitron-latin-700-normal.woff2",
    "/assets/brand/fonts/orbitron-latin-900-normal.woff2",
    "/assets/brand/icons/apple-touch-icon.png",
    "/assets/brand/icons/favicon-96x96.png",
    "/assets/brand/icons/favicon.svg",
    "/assets/brand/icons/icon-192.png",
    "/assets/brand/icons/icon-512.png",
    "/assets/brand/icons/icon-maskable-512.png",
    "/assets/brand/pwa.js?v=1",
    "/assets/css/index.css?v=1",
    "/assets/css/neural-specifications.css?v=1",
    "/assets/css/neural.css?v=1",
    "/assets/css/transformers-specifications.css?v=1",
    "/assets/css/transformers.css?v=1",
    "/assets/js/index-1.js?v=1",
    "/assets/js/index-pt-1.js?v=1",
    "/assets/js/neural-1.js?v=1",
    "/assets/js/neural-pt-1.js?v=1",
    "/assets/js/neural-specifications-1.js?v=1",
    "/assets/js/neural-specifications-pt-1.js?v=1",
    "/assets/js/transformers-1.js?v=1",
    "/assets/js/transformers-2.js?v=1",
    "/assets/js/transformers-pt-1.js?v=1",
    "/assets/js/transformers-pt-2.js?v=1",
    "/assets/js/transformers-specifications-1.js?v=1",
    "/assets/js/transformers-specifications-pt-1.js?v=1",
    "/assets/vendor/tfjs-4.10.0.min.js",
    "/assets/vendor/three-0.157.0-OrbitControls.js",
    "/assets/vendor/three-0.157.0.min.js",
    "/assets/vendor/three-LICENSE.txt",
    "/favicon.svg",
    "/site.webmanifest"
];

self.addEventListener('install', (event) => {
    event.waitUntil(caches.open(CACHE_VERSION).then((cache) =>
        Promise.all(ASSETS.map((url) => cache.add(url).catch(() => undefined)))
    ).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
    event.waitUntil(caches.keys().then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_VERSION).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim()));
});

self.addEventListener('fetch', (event) => {
    const req = event.request;
    if (req.method !== 'GET') return;
    const url = new URL(req.url);
    if (url.origin !== self.location.origin) return;
    if (req.mode === 'navigate') {
        event.respondWith(fetch(req).then((res) => {
            const copy = res.clone();
            caches.open(CACHE_VERSION).then((c) => c.put(req, copy));
            return res;
        }).catch(async () => (await caches.match(req)) || (await caches.match('/')) || caches.match('/')));
        return;
    }
    event.respondWith(caches.match(req).then((hit) => hit || fetch(req).then((res) => {
        if (res.ok) { const copy = res.clone(); caches.open(CACHE_VERSION).then((c) => c.put(req, copy)); }
        return res;
    })));
});
