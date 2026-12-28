/**
 * Run `task` over `items` with at most `limit` running at once. Results come
 * back in input order; a task that throws becomes `{ error }` for its item and
 * doesn't stop the others.
 */
export async function runPool<T, R>(items: readonly T[], limit: number, task: (item: T) => Promise<R>): Promise<Array<{ value: R } | { error: unknown }>> {
  const out: Array<{ value: R } | { error: unknown }> = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const i = next++;
      try {
        out[i] = { value: await task(items[i]!) };
      } catch (error) {
        out[i] = { error };
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(Math.max(1, limit), items.length) }, worker));
  return out;
}
