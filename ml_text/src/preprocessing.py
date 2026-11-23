"""Text cleaning, kept identical to the original notebook for v1.

The original function was called ``cleanResume``. It is renamed here,
but its regex steps are unchanged, so a model trained with this code
behaves the same as the notebook model. See MLOPS_DESIGN.md section 3,
item 7, for the known RT/cc quirk that is deliberately not fixed in v1.
"""

import re

_PUNCTUATION = re.escape("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~""")


def clean_text(text: str) -> str:
    """Clean one piece of text, exactly as the original notebook did."""
    text = str(text)
    text = re.sub(r"http\S+\s*", " ", text)  # remove URLs
    text = re.sub("RT|cc", " ", text)  # remove RT and cc (original behaviour)
    text = re.sub(r"#\S+", "", text)  # remove hashtags
    text = re.sub(r"@\S+", "  ", text)  # remove mentions
    text = re.sub("[%s]" % _PUNCTUATION, " ", text)  # remove punctuation
    text = re.sub(r"[^\x00-\x7f]", r" ", text)  # remove non-ASCII
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    return text.strip()
