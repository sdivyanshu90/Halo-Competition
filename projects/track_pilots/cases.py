"""Development tasks with executable ground truth. Each pair shares one group."""

import hashlib
import json
from dataclasses import dataclass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Case:
    group: str
    prompt: str
    answers: list
    images: tuple = ()

    @property
    def id(self):
        return hashlib.sha256(
            canonical([self.group, self.prompt, self.images]).encode()
        ).hexdigest()[:20]

    def accepts(self, prediction):
        # JSON booleans must remain distinct from integers.
        return canonical(prediction) in {canonical(answer) for answer in self.answers}
