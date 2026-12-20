from konkani_pos import cli


def test_cli_tag_sentence():
    tagged = cli.tag_sentence("हांव घरांत वता")
    assert [w for w, _ in tagged] == ["हांव", "घरांत", "वता"]
    assert tagged[0][1] == "PRON"
    assert tagged[2][1] == "VERB"


def test_cli_main_tag(capsys):
    assert cli.main(["tag", "ती शाळेंत वता"]) == 0
    out = capsys.readouterr().out
    assert "ती\tPRON" in out


def test_cli_main_stats(capsys):
    assert cli.main(["stats"]) == 0
    out = capsys.readouterr().out
    assert "train:" in out
    assert "test_unseen_stem:" in out


def test_demo_sentences_tagged():
    for sent in cli.DEMO_SENTENCES:
        tagged = cli.tag_sentence(sent)
        assert len(tagged) == len(sent.split())
