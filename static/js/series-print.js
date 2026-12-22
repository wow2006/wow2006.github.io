// Series PDF export, see layouts/series/term.print.html.
// Runs before Paged.js (which the page loads with PagedConfig.auto = false):
//  1. makes the combined page self-consistent: ids get a per-post prefix, and
//     relative links/images are resolved against each post's own permalink;
//     links to another post of the series become in-document anchors;
//  2. prepares the content for print: opens collapsed code, shows quiz answers,
//     loads every image eagerly and waits for images and fonts;
//  3. runs Paged.js into #pdf-output, then shows the "Save as PDF" toolbar
//     (and opens the print dialog at once when the URL has ?print=1).
(function () {
  'use strict';

  const status = document.getElementById('pdf-status');
  const toolbar = document.getElementById('pdf-toolbar');
  const source = document.getElementById('pdf-source');
  const output = document.getElementById('pdf-output');
  const articles = Array.from(source.querySelectorAll('article[data-permalink]'));

  // Permalinks compared without query, hash or a trailing index.html.
  const key = (url) => {
    const u = new URL(url);
    return u.origin + u.pathname.replace(/index\.html$/, '').replace(/\/?$/, '/');
  };
  const postIds = new Map(articles.map((a) => [key(a.dataset.permalink), a.id]));
  const inSvg = (el) => el.closest('svg') !== null;
  const skip = /^(?:mailto|tel|data|javascript|blob):/i;

  // An anchor to a heading or footnote of a post: "#<post id>--<id>" when it
  // exists in the document, else the post itself.
  const anchor = (postId, hash) => {
    let frag = (hash || '').replace(/^#/, '');
    try { frag = decodeURIComponent(frag); } catch (e) { /* keep it as written */ }
    if (frag && document.getElementById(postId + '--' + frag)) return '#' + postId + '--' + frag;
    return '#' + postId;
  };

  function prefixIds(article) {
    // Headings, footnotes and so on repeat from post to post ("what-we-will-learn",
    // "fn:1"), so give every id inside the post a prefix. SVG ids stay: url(#...)
    // references inside the drawing would break.
    article.querySelectorAll('[id]').forEach((el) => {
      if (!inSvg(el)) el.id = article.id + '--' + el.id;
    });
  }

  function fixLinks(article) {
    const base = article.dataset.permalink;
    article.querySelectorAll('[href], [src], [srcset]').forEach((el) => {
      if (inSvg(el) || el.hasAttribute('data-pdf-keep')) return;
      if (el.hasAttribute('srcset')) {
        el.setAttribute('srcset', el.getAttribute('srcset').split(',').map((part) => {
          const [url, ...size] = part.trim().split(/\s+/);
          return [new URL(url, base).href, ...size].join(' ');
        }).join(', '));
      }
      if (el.hasAttribute('src')) {
        const raw = el.getAttribute('src');
        if (raw && !skip.test(raw)) el.setAttribute('src', new URL(raw, base).href);
      }
      if (el.hasAttribute('href')) {
        const raw = el.getAttribute('href').trim();
        if (!raw || skip.test(raw)) return;
        if (raw.startsWith('#')) {
          el.setAttribute('href', anchor(article.id, raw));
          return;
        }
        let url;
        try { url = new URL(raw, base); } catch (e) { return; }
        const target = el.tagName === 'A' && postIds.get(key(url.href));
        el.setAttribute('href', target ? anchor(target, url.hash) : url.href);
      }
    });
  }

  // <details> does not paginate well: the copy Paged.js cuts onto the next page
  // has no <summary>, so the browser adds its own "Details" toggle there. Turn
  // each one into a plain <div> with the same attributes; the <summary> becomes
  // a <div> too.
  function unfold(details, summaryClass) {
    const div = document.createElement('div');
    for (const { name, value } of details.attributes) {
      if (name !== 'open') div.setAttribute(name, value);
    }
    div.classList.add('pdf-details');
    for (const child of Array.from(details.childNodes)) {
      if (child.nodeName === 'SUMMARY') {
        const head = document.createElement('div');
        head.className = summaryClass;
        while (child.firstChild) head.appendChild(child.firstChild);
        div.appendChild(head);
      } else {
        div.appendChild(child);
      }
    }
    details.replaceWith(div);
    return div;
  }

  // A collapsed code block: "Show code: Title (cpp, 12 lines)" -> "Title". The
  // label becomes a caption, or goes away when it would only repeat the file
  // name or the language (untitled blocks).
  function unfoldCode(details) {
    const block = unfold(details, 'pdf-code-caption');
    const caption = block.querySelector(':scope > .pdf-code-caption');
    if (!caption) return;
    const text = caption.textContent.replace(/[\u2066-\u2069]/g, '').trim();
    const colon = text.indexOf(':');
    const label = colon < 0 ? '' : text.slice(colon + 1).replace(/\s*\([^()]*\)\s*$/, '').trim();
    const file = block.querySelector('.code-file-name');
    const code = block.querySelector('code[data-lang]');
    if (!label || (file && file.textContent.trim() === label) || (code && code.dataset.lang === label)) {
      caption.remove();
    } else {
      caption.textContent = label;
    }
  }

  // The quiz, answered: the right option marked, every explanation shown.
  function unfoldQuiz(details) {
    const quiz = unfold(details, 'quiz-head');
    quiz.querySelectorAll('.quiz-q').forEach((q) => {
      const right = q.querySelector('button[value="' + q.dataset.answer + '"]');
      if (right) right.classList.add('quiz-right');
      const explain = q.querySelector('.quiz-explain');
      if (explain && explain.textContent.trim()) explain.hidden = false;
    });
  }

  // Paged.js 0.4.3 marks every element that has a style attribute without a
  // display value as "undisplayed" (modules/filters/undisplayed.js), and skips
  // such nodes when it looks for break points. So: Chroma's inline colours
  // become classes (repainted for paper in series-print.css), and any other
  // inline style gets its display value written out.
  const chroma = {
    '#f8f8f2': 'hl-p', '#f92672': 'hl-k', '#66d9ef': 'hl-t', '#e6db74': 'hl-s',
    '#ae81ff': 'hl-n', '#a6e22e': 'hl-f', '#75715e': 'hl-c', '#960050': 'hl-err',
  };
  function fixInlineStyles(root) {
    root.querySelectorAll('pre[style]').forEach((pre) => pre.removeAttribute('style'));
    root.querySelectorAll('pre span[style]').forEach((span) => {
      const style = span.getAttribute('style');
      if (/display\s*:\s*flex/.test(style)) { // a line wrapper: Paged.js cannot cut
        span.replaceWith(...span.childNodes);  // a code block between flex boxes
        return;
      }
      const color = /(?:^|;)\s*color\s*:\s*(#[0-9a-f]{6})/i.exec(style);
      if (color && chroma[color[1].toLowerCase()]) span.classList.add(chroma[color[1].toLowerCase()]);
      if (/font-weight\s*:\s*bold/.test(style)) span.classList.add('hl-b');
      if (/font-style\s*:\s*italic/.test(style)) span.classList.add('hl-i');
      if (/text-decoration\s*:\s*underline/.test(style)) span.classList.add('hl-u');
      span.removeAttribute('style');
    });
    // Read every value first, then write: interleaving would restyle the page
    // once per element (KaTeX alone has thousands of styled spans).
    const styled = Array.from(root.querySelectorAll('[style]'))
      .filter((el) => !el.style.display && !el.closest('svg'));
    const displays = styled.map((el) => getComputedStyle(el).display);
    styled.forEach((el, i) => { el.style.display = displays[i]; });
  }

  function waitForImages(root, ms) {
    const imgs = Array.from(root.querySelectorAll('img'));
    imgs.forEach((img) => {
      img.loading = 'eager';
      img.decoding = 'sync';
    });
    const loads = imgs.map((img) => img.complete ? Promise.resolve() : new Promise((done) => {
      img.addEventListener('load', done, { once: true });
      img.addEventListener('error', done, { once: true });
    }));
    const timeout = new Promise((done) => setTimeout(done, ms));
    return Promise.race([Promise.all(loads), timeout]);
  }

  function exportDate() {
    const el = document.getElementById('pdf-date');
    if (!el) return;
    try {
      // Latin digits, as in the post dates Hugo writes.
      const lang = el.dataset.lang + '-u-nu-latn';
      el.textContent = new Intl.DateTimeFormat(lang, { dateStyle: 'long' }).format(new Date());
    } catch (e) { /* keep the build date */ }
  }

  async function run() {
    articles.forEach(prefixIds); // all of them first: links point across posts
    articles.forEach(fixLinks);
    // Interactive demos cannot go on paper: leave a link to them instead.
    source.querySelectorAll('iframe[src]').forEach((frame) => {
      const p = document.createElement('p');
      const a = document.createElement('a');
      p.className = 'pdf-iframe';
      const url = document.createElement('bdi');
      url.dir = 'ltr';
      url.textContent = frame.src;
      a.href = frame.src;
      a.append(frame.title ? frame.title + ': ' : '', url);
      p.append('▶ ', a);
      frame.replaceWith(p);
    });
    // "**Previous:** [post]" / "**Next:** [post]" lines: the PDF is read in order.
    source.querySelectorAll('.post-content p').forEach((p) => {
      const [label, link] = p.children;
      if (p.children.length === 2 && label.tagName === 'STRONG' && link.tagName === 'A' &&
          /:\s*$/.test(label.textContent) && p.firstElementChild === label &&
          p.textContent.replace(label.textContent, '').replace(link.textContent, '').trim() === '' &&
          (link.getAttribute('href') || '').startsWith('#post-')) {
        p.remove();
      }
    });
    // Innermost first, in case one <details> holds another.
    Array.from(source.querySelectorAll('details')).reverse().forEach((d) => {
      if (d.classList.contains('quiz')) unfoldQuiz(d); else unfoldCode(d);
    });
    fixInlineStyles(source);
    // Short code blocks should not be cut across two pages; long ones must be.
    source.querySelectorAll('pre').forEach((pre) => {
      if (pre.textContent.split('\n').length <= 25) pre.classList.add('pdf-short');
    });
    exportDate();

    await waitForImages(source, 60000);
    await document.fonts.ready;

    const content = document.createDocumentFragment();
    while (source.firstChild) content.appendChild(source.firstChild);
    source.remove();
    document.body.classList.remove('pdf-preparing');

    await window.PagedPolyfill.preview(content, undefined, output);
    await document.fonts.ready;

    status.hidden = true;
    toolbar.hidden = false;
    document.documentElement.dataset.paged = 'done';
    document.getElementById('pdf-print').addEventListener('click', () => window.print());
    if (new URLSearchParams(location.search).get('print') === '1') {
      setTimeout(() => window.print(), 300);
    }
  }

  run().catch((err) => {
    console.error(err);
    status.textContent = status.dataset.failed;
    status.classList.add('pdf-error');
    document.documentElement.dataset.paged = 'failed';
  });
})();
