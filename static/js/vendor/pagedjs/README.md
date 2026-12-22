# Paged.js 0.4.3 (vendored)

`paged.polyfill.min.js` is `dist/paged.polyfill.min.js` from the npm package
`pagedjs@0.4.3`, unchanged (MIT, see `LICENSE.md`):

- https://www.npmjs.com/package/pagedjs/v/0.4.3
- https://unpkg.com/pagedjs@0.4.3/dist/paged.polyfill.min.js
- source: https://github.com/pagedjs/pagedjs

npm integrity (of the package tarball):
`sha512-YtAN9JAjsQw1142gxEjEAwXvOF5nYQuDwnQ67RW2HZDkMLI+b4RsBE37lULZa9gAr6kDAOGBOhXI4wGMoY3raw==`

Used by the series PDF export (`layouts/series/term.print.html`), which sets
`window.PagedConfig = { auto: false }` and calls `PagedPolyfill.preview()` itself.
To update, replace the file with the same file from a newer release and
re-test the English and Arabic exports.
sha256 of `paged.polyfill.min.js`:
`f44e35a6d5106d819c3415fd38591de04d3834343c14e50a562b84257e204692`
