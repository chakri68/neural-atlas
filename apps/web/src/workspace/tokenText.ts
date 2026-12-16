/** Visible stand-ins for whitespace and control characters in token pieces. */
export function tokenText(piece: string): string {
  let out = "";
  let i = 0;
  for (const ch of piece) {
    const c = ch.codePointAt(0)!;
    if (i === 0 && ch === " ") out += "␣";
    else if (ch === "\n") out += "⏎";
    else if (ch === "\t") out += "⇥";
    else if (c < 0x20 || (c >= 0x7f && c <= 0x9f)) out += "·";
    else out += ch;
    i++;
  }
  return out;
}
