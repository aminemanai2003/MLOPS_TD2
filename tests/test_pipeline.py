import unittest
from model_pipeline import prepare_data, train_model

class TestPipeline(unittest.TestCase):
    def test_prepare_data(self):
        X_train, X_test, y_train, y_test = prepare_data("insurance.csv")
        self.assertGreater(len(X_train), 0, "X_train should not be empty")
        self.assertGreater(len(y_train), 0, "y_train should not be empty")

if __name__ == "__main__":
    unittest.main()

