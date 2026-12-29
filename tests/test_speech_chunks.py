from backend.speech_chunks import split_sentences


def test_keeps_all_text():
    text = "Namaste. Tirupati is a famous temple town in Andhra Pradesh. Enjoy your visit!"
    assert " ".join(split_sentences(text)) == text
