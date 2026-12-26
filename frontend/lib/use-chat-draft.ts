'use client';

import { useCallback, useState, type SetStateAction } from 'react';

type Draft = { text: string; example?: boolean; preserved?: boolean };

export function useChatDraft() {
  const [draft, setDraft] = useState<Draft>({ text: '' });

  // Manual edits (including editing back to the example's original text)
  // and voice transcriptions belong to the visitor, even after locale changes.
  const setInput = useCallback((update: SetStateAction<string>) => {
    setDraft(previous => ({ text: typeof update === 'function' ? update(previous.text) : update }));
  }, []);

  const chooseExample = useCallback((text: string) => {
    setDraft(previous => previous.text.trim() && !previous.example
      ? { ...previous, preserved: true }
      : { text, example: true });
  }, []);

  return { input: draft.text, setInput, chooseExample, draftPreserved: draft.preserved };
}
