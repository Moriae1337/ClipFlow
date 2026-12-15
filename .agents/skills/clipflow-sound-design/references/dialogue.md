# Keep the intended voice and its surroundings

Use select_source_audio before preparation to distinguish language variants,
commentary and separate backgrounds. A stream ordinal can differ from the
container index. Follow the returned single-stream video through preparation,
line search and mixing. Keep the original for any other required streams.

Find the line and its neighbors with find_lines. Inspect uncertain speakers,
overlap and word boundaries before trimming. For a song-based chapter,
with try_cut(include_words=true),
check the source and preview spans and word warnings. Missing timing needs
review. For an interior word accent use a reviewed word_sync in try_cut or
revise_dialogue. Check the first consonant and last syllable in the render.

Try the source first. If competing sound hides words, mute competing additions
before isolating speech. Compare separate_audio stems with the original for
lost endings, watery consonants and room changes. A stem exported from a
source excerpt starts on its own clock. Avoid applying the source offset twice.
Retain or restore a separate room bed where needed, without duplicating speech.
Check words in context and listen across the joins. Activity alone cannot
confirm intelligibility, speaker identity or lip sync.
