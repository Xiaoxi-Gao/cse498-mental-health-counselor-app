import os
import hmac
import hashlib
import base64


# =========================================================
# PASSWORD HASHING
# =========================================================

PBKDF2_ITERATIONS = 200_000


def hash_password(password):
    """
    Hash a password using PBKDF2-HMAC-SHA256.

    Stored format:
    iterations$salt$hash
    """

    salt = os.urandom(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS
    )

    salt_b64 = base64.b64encode(
        salt
    ).decode("utf-8")

    hash_b64 = base64.b64encode(
        password_hash
    ).decode("utf-8")

    return (
        f"{PBKDF2_ITERATIONS}"
        f"${salt_b64}"
        f"${hash_b64}"
    )


# =========================================================
# PASSWORD VERIFICATION
# =========================================================

def verify_password(
    password,
    stored_password_hash
):
    """
    Verify a plain-text password against
    the stored PBKDF2 password hash.
    """

    try:

        iterations_text, salt_b64, hash_b64 = (
            stored_password_hash.split("$")
        )

        iterations = int(
            iterations_text
        )

        salt = base64.b64decode(
            salt_b64
        )

        expected_hash = base64.b64decode(
            hash_b64
        )

        calculated_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations
        )

        return hmac.compare_digest(
            calculated_hash,
            expected_hash
        )

    except Exception:

        return False


# =========================================================
# EMAIL NORMALIZATION
# =========================================================

def normalize_email(email):
    """
    Normalize email before storing/comparing.
    """

    return email.strip().lower()


# =========================================================
# BASIC EMAIL CHECK
# =========================================================

def is_valid_email(email):
    """
    Simple email validation suitable
    for this course project.
    """

    email = normalize_email(
        email
    )

    if not email:

        return False

    if "@" not in email:

        return False

    local_part, domain = email.rsplit(
        "@",
        1
    )

    if not local_part:

        return False

    if "." not in domain:

        return False

    return True


# =========================================================
# PASSWORD POLICY
# =========================================================

def validate_password(password):
    """
    Returns:
        (True, "")
    or:
        (False, error_message)
    """

    if len(password) < 8:

        return (
            False,
            "Password must contain at least 8 characters."
        )

    if not any(
        character.isalpha()
        for character in password
    ):

        return (
            False,
            "Password must contain at least one letter."
        )

    if not any(
        character.isdigit()
        for character in password
    ):

        return (
            False,
            "Password must contain at least one number."
        )

    return (
        True,
        ""
    )