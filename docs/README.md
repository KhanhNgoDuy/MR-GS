# MR-GS project page

Static page built on the [Nerfies](https://github.com/nerfies/nerfies.github.io) template (Bulma; CC BY-SA 4.0, credited in the footer). No build step. Open `index.html` in a browser to preview, or run
`python3 -m http.server 8000` in this folder and visit http://localhost:8000.

## Before publishing
- Paper / arXiv / Code buttons: replace `href="#"` with the real links in `index.html` and remove the `disabled` class.
- BibTeX: update pages / DOI once the ICIP proceedings are out.

## Hosting
The page is served by GitHub Pages from the `docs/` folder of the `main` branch:
https://khanhngoduy.github.io/MR-GS/. Pushing changes to `docs/` updates it within about a minute.
