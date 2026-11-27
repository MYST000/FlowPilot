"""KV control errors shared by native manager and lightweight policy code."""


class KVControlError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)
