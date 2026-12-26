import unittest

from subgrid.pv4_refit import RULES, grouped_folds


class GroupedFoldTests(unittest.TestCase):
    def test_components_stay_whole_and_folds_balance(self):
        comps = [['a', 'b', 'c', 'd'], ['e'], ['f'], ['g'], ['h'], ['i', 'x'], ['j'], ['k'], ['l'], ['m']]
        train = {a for c in comps for a in c} - {'x'}
        fold = grouped_folds(train, comps)
        self.assertEqual(set(fold), train)
        for c in comps:
            self.assertEqual(len({fold[a] for a in c if a in train}), 1)
        sizes = [sum(v == k for v in fold.values()) for k in range(RULES['train_oof_folds'])]
        self.assertLessEqual(max(sizes) - min(sizes), 3)
        self.assertEqual(fold, grouped_folds(train, comps))


if __name__ == '__main__':
    unittest.main()
