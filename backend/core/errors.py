"""Domain errors that a route must translate into something other than a 500 (ADR-044).

The upload route ends in `except Exception -> 500`, which is right for a surprise and wrong
for a rule the service enforced on purpose. An error here means "the service refused, and
the refusal is part of the contract" - so each one carries what the caller needs to act,
not just a message.
"""


class DuplicateDocument(Exception):
    """This tenant already holds a document with these exact bytes (ADR-044).

    Carries the existing doc_id because the only useful answer to "you already have this"
    is "here is the one you have" - and because a re-upload that silently created a second
    row is what made `q16`'s doc_id move under the golden set.
    """

    def __init__(self, doc_id: str, filename: str, file_hash: str):
        self.doc_id = doc_id
        self.filename = filename
        self.file_hash = file_hash
        super().__init__(f"already stored as {filename} (doc_id {doc_id})")
