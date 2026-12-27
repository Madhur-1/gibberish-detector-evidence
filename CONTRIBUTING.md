# How to add your work

You wrote a paper, thesis or report that uses or names the Hugging Face model
`madhurjindal/autonlp-Gibberish-Detector-492513457`, and it is not in `works.csv`. Here is how to add it.

1. Search `works.csv` for your title or DOI first.
2. Open an issue at https://github.com/Madhur-1/gibberish-detector-evidence/issues. Title it "Add: " and your title.
3. Put this in it:
   - title, authors, year, venue and type of work;
   - a stable link: DOI, arXiv, ACL Anthology or OpenReview;
   - what the work does with the model: used in the method, compared against, or mentioned;
   - how the model enters: you name it, or you ran it through a framework. Say which framework and which version;
   - the exact passage, at most 40 words, that names the model or the framework feature;
   - where the passage is: reference list, footnote, body text or table. A page or section number helps;
   - a public link where the passage can be opened. If the paper is behind a paywall, point to an open copy such as a preprint.
4. The passage is then opened and checked against the source. If it holds, the row is added as confirmed at the next build.

To correct a row, send the row `id`, the field, the right value and the source that shows it, the same way.

A pull request is welcome too. The files are built by a script, so put your row in the pull request text, or add it to `works.csv` with the same columns. It is checked the same way before the next build.

Tools and repositories can be proposed the same way, with a link to the file and line that loads the model.

Please do not send private documents, text you may not share, or personal data.
