"""Check that the pinned short revision can actually be reused offline."""

import unittest

from prepare_vocos_cache import FILES, MODEL, REVISION, ensure_cached


class VocosCacheTest(unittest.TestCase):
    def test_missing_short_ref_is_resolved_then_rechecked_offline(self):
        cached = set()
        calls = []
        def download(**kw):
            calls.append(kw)
            if kw["local_files_only"] and kw["filename"] not in cached:
                raise FileNotFoundError(kw["filename"])
            cached.add(kw["filename"])
            return "/snapshot/" + kw["filename"]
        paths = ensure_cached(download, FileNotFoundError)
        self.assertEqual(set(paths), set(FILES))
        self.assertTrue(all(c["repo_id"] == MODEL and c["revision"] == REVISION for c in calls))
        self.assertEqual(sum(not c["local_files_only"] for c in calls), 2)
        self.assertTrue(all(c["local_files_only"] for c in calls[-2:]))

    def test_existing_cache_never_makes_an_online_request(self):
        def download(**kw):
            self.assertTrue(kw["local_files_only"])
            return "/snapshot/" + kw["filename"]
        self.assertEqual(len(ensure_cached(download, FileNotFoundError)), 2)

    def test_network_failure_is_not_reported_as_ready(self):
        def download(**kw):
            if kw["local_files_only"]:
                raise FileNotFoundError()
            raise ConnectionError("network unreachable")
        with self.assertRaises(ConnectionError):
            ensure_cached(download, FileNotFoundError)


if __name__ == "__main__":
    unittest.main()
