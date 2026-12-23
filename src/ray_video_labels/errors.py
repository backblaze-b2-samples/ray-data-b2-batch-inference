"""Error types the CLI maps to distinct exit codes.

Every message is safe to print: none carries a credential, bucket name or account id.
"""

SETUP_DOC = "docs/setup-b2.md#if-it-does-not-work"


class SampleError(Exception):
    exit_code = 1


class ConfigError(SampleError):
    """Missing or invalid configuration (environment, .env or flags)."""

    exit_code = 2


class PrerequisiteError(SampleError):
    """A required input or earlier step is missing (no clips, no labels, no release)."""

    exit_code = 3


class AccessDenied(SampleError):
    """B2 refused a request for a prefix: the key's bucket, prefix or capabilities do not allow it."""

    exit_code = 4

    def __init__(self, prefix: str, key_role: str = "source", invalid_key: bool = False):
        self.prefix = prefix
        self.key_role = key_role
        self.invalid_key = invalid_key
        variables = ("B2_APPLICATION_KEY_ID_2 and B2_APPLICATION_KEY_2" if key_role == "delivery"
                     else "B2_APPLICATION_KEY_ID and B2_APPLICATION_KEY")
        if invalid_key:
            message = (f"B2 rejected the {key_role} key itself ({variables}): the key ID or its secret is "
                       f"wrong, swapped or from different keys (InvalidAccessKeyId or SignatureDoesNotMatch). "
                       f"See {SETUP_DOC}")
        else:
            message = (f"B2 refused access to prefix '{prefix}' with the {key_role} key ({variables}). "
                       f"The key's bucket, prefix or capabilities do not cover it: see {SETUP_DOC}")
        super().__init__(message)


class StorageError(SampleError):
    """B2 or the network failed in a way the user cannot fix by changing configuration."""

    exit_code = 5


class IntegrityError(SampleError):
    """A checksum, row count or coverage check failed."""

    exit_code = 6


class LabelingError(SampleError):
    """The Ray job failed for a reason other than storage (a model, the device or the cluster)."""

    exit_code = 7


class Interrupted(SampleError):
    """Ctrl+C or SIGTERM during labeling. Written labels are kept and the run can be resumed."""

    exit_code = 130
