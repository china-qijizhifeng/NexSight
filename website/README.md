# NexSight project website

A dependency-free research project page built from the NexSight manuscript and figure assets. The directory is a complete static site: `index.html`, `styles.css`, `app.js`, the favicon, and `assets/` (including the paper with supplementary material).

## Preview locally

From the repository root:

```bash
python3 -m http.server 8000 --directory website
```

Open <http://localhost:8000>. No package installation or build step is required.

## GitHub Pages deployment

This change does not enable hosting or change repository visibility. When ready to publish:

1. Select an approved GitHub Pages publishing method in the repository's **Settings → Pages**.
2. For **GitHub Actions**, upload the contents of `website/` as the Pages artifact and deploy it with the official Pages deployment actions. There is no build command.
3. Alternatively, copy the contents of `website/` to the root of a dedicated publishing branch and select that branch's root in Pages settings. GitHub's branch-based publishing does not serve an arbitrary `website/` subdirectory.
4. Check the repository's Pages availability and intended audience before enabling deployment. Source-repository privacy and website visibility are separate settings.

All page asset paths are relative and support hosting under a repository subpath. Set `og:image` in `index.html` to the final public site origin when publishing. Repository links currently require access to `china-qijizhifeng/NexSight`; update availability wording when the repository becomes public. Add an arXiv identifier only after its public URL is confirmed.

## Updating content

- **Text, links, author affiliations and citation:** `index.html`.
- **Capability counts and exact model scores:** `app.js`.
- **Visual design and responsive layout:** `styles.css`.
- **Paper and scientific figures:** `assets/`.

The reported SightLine results use 310 tasks from 108 videos. Full-harness results, matched-budget temporal-selection diagnostics, and external Direct-64 transfer are presented separately. Preserve those protocol distinctions when editing scores or captions.

Interactive features include accessible method/result tabs, capability details, exact-score expansion, figure enlargement, and BibTeX copying. Desktop and mobile checks were performed at 1440×1000 and 390×844.
