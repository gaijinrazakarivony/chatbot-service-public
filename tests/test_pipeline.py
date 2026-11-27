"""Test de bout en bout sans réseau ni Ollama réel :  python -m unittest"""
import io, json, os, shutil, sys, tempfile, unittest, urllib.request, zipfile, threading
from pathlib import Path

HERE = Path(__file__).parent
TMP = Path(tempfile.mkdtemp())
os.environ["SPCHAT_DATA_DIR"] = str(TMP)
os.environ["OLLAMA_URL"] = "http://127.0.0.1:11999"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))

import fake_ollama  # noqa: E402
from spchat import config, download, index, parse, rag, server  # noqa: E402


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = fake_ollama.start(11999)
        z = TMP / "sample.zip"
        with zipfile.ZipFile(z, "w") as f:
            for p in (HERE / "data").glob("*.xml"):
                f.write(p, f"vosdroits/{p.name}")
        download.download(["part"], zip_file=str(z))

    def test_1_parse(self):
        docs = list(parse.iter_docs())
        self.assertEqual([d.id for d in docs], ["F1342"])  # N19810 ignorée
        d = docs[0]
        self.assertEqual(d.url, "https://www.service-public.gouv.fr/particuliers/vosdroits/F1342")
        allt = "\n".join(" > ".join(s.path) + ": " + s.text for s in d.sections)
        self.assertIn("6 mois", allt)
        self.assertIn("Personne majeure > Où faire la demande ?", allt)
        self.assertIn("- Justificatif de domicile", allt)
        self.assertIn("À noter : La carte est gratuite", allt)
        self.assertIn("Perte ou vol | 25 €", allt)
        self.assertIn("Personne mineure", allt)
        self.assertNotIn("Lien à ignorer", allt)
        self.assertNotIn("Pré-demande", allt)

    def test_2_split(self):
        text = "\n".join(f"Paragraphe numéro {i} " + "mot " * 60 for i in range(30))
        parts = index.split_text(text, 1500, 200)
        self.assertTrue(all(len(p) <= 1500 + 400 for p in parts))
        self.assertGreater(len(parts), 3)
        self.assertEqual(index.split_text("court", 1500, 200), ["court"])
        long = "x" * 5000
        self.assertTrue(all(len(p) <= 1500 for p in index.split_text(long, 1500, 200)))

    def test_3_index_and_chat(self):
        index.build()
        idx = index.Index()
        hits = idx.search("mineur parent")
        self.assertEqual(hits[0]["doc_id"], "F1342")
        index.build()  # 2e passage : tout vient du cache
        bot = rag.Bot()
        hits, stream = bot.answer("Combien coûte une carte perdue ?")
        self.assertEqual("".join(stream), "D'après les fiches [1].")

        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(bot))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.assertIn(b"Assistant", urllib.request.urlopen(base + "/").read())
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        self.assertEqual(info["n_docs"], 1)
        req = urllib.request.Request(base + "/api/chat", method="POST",
                                     data=json.dumps({"question": "prix ?"}).encode(),
                                     headers={"Content-Type": "application/json"})
        lines = [json.loads(l) for l in urllib.request.urlopen(req).read().splitlines()]
        self.assertIn("sources", lines[0])
        self.assertTrue(lines[-1].get("done"))
        httpd.shutdown()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
