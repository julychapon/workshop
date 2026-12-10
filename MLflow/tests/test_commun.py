from commun.donnees import charger, decouper
from commun.metriques import evaluer


def test_breast_cancer_classe_positive_maligne():
    x, y = charger()
    assert x.shape == (569, 30)
    # 212 tumeurs malignes dans le jeu : ce sont elles qui valent 1.
    assert int(y.sum()) == 212


def test_decoupage_60_20_20_stratifie():
    x, y = charger()
    d = decouper(x, y)
    assert len(d.y_train) + len(d.y_val) + len(d.y_test) == 569
    assert abs(len(d.y_val) - len(d.y_test)) <= 1
    for part in (d.y_train, d.y_val, d.y_test):
        assert abs(part.mean() - y.mean()) < 0.03
    assert set(d.x_train.index).isdisjoint(d.x_test.index)


def test_metriques_valeurs_connues():
    m = evaluer([1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 1])
    assert m["recall"] == 0.5
    assert round(m["precision"], 3) == 0.667
