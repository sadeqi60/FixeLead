// Writes the logo files in fixel_dbs_app/static/brand/ from the shapes in brand.js.
import { readFileSync, writeFileSync } from "node:fs";

const code = readFileSync(new URL("../fixel_dbs_app/static/brand.js", import.meta.url), "utf8")
  .replace(/new URL\("[^"]*", import\.meta\.url\)\.href/, '""');
const { BRAND, lockupSVG, markSVG, tileSVG } = await import(`data:text/javascript,${encodeURIComponent(code)}`);

const night = "#ededed";
const files = {
  "logo.svg": lockupSVG(64, { ink: BRAND.ink }),
  "logo-on-dark.svg": lockupSVG(64, { ink: night }),
  "mark.svg": markSVG(64, { ink: BRAND.ink }),
  "mark-on-dark.svg": markSVG(64, { ink: night }),
  "favicon.svg": tileSVG(),
};
for (const [name, svg] of Object.entries(files)) {
  writeFileSync(new URL(`../fixel_dbs_app/static/brand/${name}`, import.meta.url), svg.replace('<svg class=""', '<svg xmlns="http://www.w3.org/2000/svg"') + "\n");
}
