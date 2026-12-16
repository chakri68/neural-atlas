import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/jetbrains-mono/700.css";
import "@fontsource/press-start-2p/400.css";

/**
 * Load every face now, not on first use: the faces are split by unicode-range, and a page that
 * goes offline after loading must still be able to draw the workspace text.
 */
const SAMPLE = "Aa0 -+.,:/\u00b7\u2212\u2192";
if (typeof document !== "undefined" && document.fonts) {
  for (const spec of [
    '400 1em "JetBrains Mono"',
    '500 1em "JetBrains Mono"',
    '700 1em "JetBrains Mono"',
    '400 1em "Press Start 2P"',
  ])
    void document.fonts.load(spec, SAMPLE).catch(() => {});
}
