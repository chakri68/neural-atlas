import howItWorks from "./pages/how-it-works.md?raw";
import readingTheAtlas from "./pages/reading-the-atlas.md?raw";
import partsAndMapping from "./pages/parts-and-mapping.md?raw";
import recordings from "./pages/recordings.md?raw";
import localLab from "./pages/local-lab.md?raw";
import shortcuts from "./pages/shortcuts.md?raw";
import glossary from "./pages/glossary.md?raw";
import format from "./pages/format.md?raw";

export interface DocPage {
  slug: string;
  /** Sidebar label (the page's own heading is in the markdown). */
  title: string;
  source: string;
}

/** Docs pages in reading order. */
export const PAGES: readonly DocPage[] = [
  { slug: "how-it-works", title: "How it works", source: howItWorks },
  {
    slug: "reading-the-atlas",
    title: "Reading the atlas",
    source: readingTheAtlas,
  },
  {
    slug: "parts-and-mapping",
    title: "Parts and mapping",
    source: partsAndMapping,
  },
  { slug: "recordings", title: "Recordings", source: recordings },
  { slug: "local-lab", title: "Local model lab", source: localLab },
  { slug: "shortcuts", title: "Keyboard shortcuts", source: shortcuts },
  { slug: "glossary", title: "Glossary", source: glossary },
  { slug: "format", title: "File format", source: format },
];
