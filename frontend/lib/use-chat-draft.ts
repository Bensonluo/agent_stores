'use client';

import { useCallback, useState, type SetStateAction } from 'react';

type ExampleSource = 'selected' | 'support-entry';
type Draft = { text: string; example?: ExampleSource; preserved?: boolean };

export function useChatDraft() {
  const [draft, setDraft] = useState<Draft>({ text: '' });

  // Manual edits (including editing back to the example's original text)
  // and voice transcriptions belong to the visitor, even after locale changes.
  const setInput = useCallback((update: SetStateAction<string>) => {
    setDraft(previous => ({ text: typeof update === 'function' ? update(previous.text) : update }));
  }, []);

  const chooseExample = useCallback((text: string, source: ExampleSource = 'selected') => {
    setDraft(previous => previous.text.trim() && !previous.example
      ? { ...previous, preserved: true }
      : { text, example: source });
  }, []);

  // Only the automatic prompt belongs to the entry that supplied it.
  const clearSupportPrefill = useCallback(() => {
    setDraft(previous => previous.example === 'support-entry' ? { text: '' } : previous);
  }, []);

  return { input: draft.text, setInput, chooseExample, clearSupportPrefill, draftPreserved: draft.preserved };
}
