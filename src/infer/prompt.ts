/**
 * Encode a character-level prompt, skipping characters outside the vocabulary.
 * `skipped` counts dropped characters so the UI can report them.
 * `truncated` is true when more than `limit` in-vocabulary characters were cut.
 */
export function encodePromptSkipping(
  text: string,
  stoi: Map<string, number>,
  limit: number,
): { ids: number[]; skipped: number; truncated: boolean } {
  const ids: number[] = [];
  let skipped = 0;
  for (const ch of text) {
    const id = stoi.get(ch);
    if (id === undefined) skipped++;
    else ids.push(id);
  }
  const truncated = ids.length > limit;
  return { ids: ids.slice(0, limit), skipped, truncated };
}
