# Preprocessing pipeline - cleans the lyrics before a transformer reads them
#
# Only the lyrics are used: artist, year, title and features never reach the model,
# so it has to guess the genre from the words. Every step can be switched on or off,
# which lets Optuna test which cleaning helps.

from tqdm import tqdm

from tools.lyric_cleaning import (
    clean_brackets,
    clean_unbracketed_headers,
    deduplicate_lines,
    remove_snippet_notice,
    shorten_elongations,
)
from tools.song_structure import clean_roles
from tools.text_quality import normalize_lyrics


class PreprocessingPipeline:
    """cleans song lyrics. each option switches one cleaning step on or off.

    nothing is learned from the data, so the same cleaning can be used on the
    training, validation, holdout and test songs without any leakage.
    """

    def __init__(self, section_roles=False, remove_section_headers=False,
                 remove_repeated_lines=False, remove_sung_brackets=False,
                 remove_unknown_markers=True, shorten_elongations=False,
                 remove_snippet_notice=True, lowercase=False):
        """store which cleaning steps are switched on."""
        self.section_roles = section_roles
        self.remove_section_headers = remove_section_headers
        self.remove_repeated_lines = remove_repeated_lines
        self.remove_sung_brackets = remove_sung_brackets
        self.remove_unknown_markers = remove_unknown_markers
        self.shorten_elongations = shorten_elongations
        self.remove_snippet_notice = remove_snippet_notice
        self.lowercase = lowercase

    def clean_song(self, text):
        """run every switched-on cleaning step, in order, on the lyrics of one song."""
        # Fix broken accents, curly quotes and invisible characters first
        text = normalize_lyrics(text, preserve_lines=True)

        # "Lyrics from Snippet" is a note from the website, not part of the song
        if self.remove_snippet_notice:
            text = remove_snippet_notice(text)

        # "ooooooh" and "oooh" become the same word
        if self.shorten_elongations:
            text = shorten_elongations(text)

        # [Verse 1: Drake] becomes [verse]: the structure stays, the artist name goes
        if self.section_roles:
            text = clean_roles(text)

        # Performer names and production credits are always removed, they can name the artist
        text = clean_brackets(
            text,
            remove_section_headers=self.remove_section_headers,
            remove_performer_names=True,
            remove_production_credits=True,
            remove_unknown_markers=self.remove_unknown_markers,
            remove_sung_brackets=self.remove_sung_brackets,
        )
        text = clean_unbracketed_headers(text, remove_section_headers=self.remove_section_headers)

        # A chorus sung four times is read only once, leaving room for other lines
        if self.remove_repeated_lines:
            text = deduplicate_lines(text)
        if self.lowercase:
            text = text.lower()
        return text

    def transform(self, lyrics):
        """clean a list (or series) of lyrics and return a list of cleaned texts."""
        cleaned = []
        for text in tqdm(list(lyrics), desc="Cleaning lyrics", disable=len(lyrics) < 2000):
            cleaned.append(self.clean_song(text))
        return cleaned


def make_cleaning(options):
    """build the pipeline from a dictionary of options, e.g. the "cleaning" part of the settings."""
    return PreprocessingPipeline(
        section_roles=options["section_roles"],
        remove_section_headers=options["remove_section_headers"],
        remove_repeated_lines=options["remove_repeated_lines"],
        remove_sung_brackets=options["remove_sung_brackets"],
        remove_unknown_markers=options["remove_unknown_markers"],
        shorten_elongations=options["shorten_elongations"],
        remove_snippet_notice=options["remove_snippet_notice"],
        lowercase=options["lowercase"],
    )
