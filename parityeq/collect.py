import hashlib


def short_hash(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]
