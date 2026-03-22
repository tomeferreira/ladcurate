// convert.js
const fs = require('fs')
const vm = require('vm')
const { JSDOM } = require('jsdom')

const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>', {
  url: 'http://localhost'
})
const w = dom.window

Object.defineProperty(w.HTMLElement.prototype, 'innerText', {
  get() { return this.textContent ?? '' },
  configurable: true
})

const context = {
  document: w.document,
  window: w,
  Node: w.Node,
  DOMParser: w.DOMParser,
  HTMLElement: w.HTMLElement,
  HTMLHeadingElement: w.HTMLHeadingElement,
  HTMLParagraphElement: w.HTMLParagraphElement,
  Element: w.Element,
  NodeList: w.NodeList,
  localStorage: w.localStorage,
  console: console,
}

const bundleCode = fs.readFileSync('./dist/card-builder.js', 'utf8')

vm.runInNewContext(bundleCode, context)

const CardBuilder = context.CardBuilder

const inputFile = process.argv[2]
const outputFile = process.argv[3] || inputFile.replace(/\.md$/, '.html')

if (!inputFile) {
  console.error('Usage: node convert.js <input.md> [output.html]')
  process.exit(1)
}

const markdown = fs.readFileSync(inputFile, 'utf8')
const cardElement = CardBuilder.markdownToHTMLCard(markdown)

const html = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Data Card</title>
  <link rel="stylesheet" href="dist/card-default.css">
</head>
<body>
  <div id="card-container">
    ${cardElement.outerHTML}
  </div>
  <script src="dist/card-builder.js"></script>
  <script src="dist/card-interactions.js"></script>
</body>
</html>`

fs.writeFileSync(outputFile, html, 'utf8')
console.log(`Written to ${outputFile}`)