#include "tensora_test.hpp"

#include "tensora/data/dataloader.hpp"
#include "tensora/data/text.hpp"

using namespace tensora;
using namespace tensora::data;

TENSORA_TEST(the_vocabulary_is_the_sorted_set_of_characters_in_the_corpus) {
    const CharVocabulary vocabulary("banana bread");

    // ' ', a, b, d, e, n, r
    TT_CHECK_EQ(vocabulary.size(), 7);
    TT_CHECK_EQ(vocabulary.encode(' '), 0);
    TT_CHECK(vocabulary.decode(0) == ' ');

    const std::vector<Index> tokens = vocabulary.encode_all("bread");
    TT_CHECK(vocabulary.decode_all(tokens) == "bread");
}

TENSORA_TEST(the_vocabulary_rejects_characters_it_never_saw) {
    const CharVocabulary vocabulary("abc");
    TT_REQUIRE_THROWS(vocabulary.encode('z'), IndexError);
    TT_REQUIRE_THROWS(vocabulary.decode(3), IndexError);
    TT_REQUIRE_THROWS(CharVocabulary(""), Error);
}

TENSORA_TEST(text_windows_pair_a_context_with_the_same_context_shifted_by_one) {
    const CharVocabulary vocabulary("abcdef");
    const TextDataset    dataset(vocabulary.encode_all("abcdef"), 3);

    TT_CHECK_EQ(dataset.size(), 3);

    const Sample first = dataset.get(0);
    TT_CHECK(first.input.shape() == Shape{3});
    TT_CHECK(first.target.shape() == Shape{3});
    for (Index i = 0; i < 3; ++i) {
        TT_CHECK_NEAR(first.input.flat(i), static_cast<Scalar>(i), 1e-6);
        TT_CHECK_NEAR(first.target.flat(i), static_cast<Scalar>(i + 1), 1e-6);
    }

    const Sample last = dataset.get(2);
    TT_CHECK_NEAR(last.input.flat(0), 2, 1e-6);
    TT_CHECK_NEAR(last.target.flat(2), 5, 1e-6);
    TT_REQUIRE_THROWS(dataset.get(3), IndexError);
}

TENSORA_TEST(the_split_is_positional_so_validation_text_is_never_seen_in_training) {
    const CharVocabulary vocabulary("abcdefghij");
    const TextSplit      split = split_text(vocabulary.encode_all("abcdefghij"), 2,
                                            static_cast<Scalar>(0.7));

    TT_CHECK_EQ(split.train.size(), 5);
    TT_CHECK_EQ(split.validation.size(), 1);
    const Sample first_validation = split.validation.get(0);
    TT_CHECK_NEAR(first_validation.input.flat(0), 7, 1e-6);

    TT_REQUIRE_THROWS(split_text(vocabulary.encode_all("abcdefghij"), 2, 1), Error);
}

TENSORA_TEST(text_windows_collate_into_batches_like_any_other_dataset) {
    const CharVocabulary vocabulary("abcdefgh");
    const TextDataset    dataset(vocabulary.encode_all("abcdefgh"), 4);
    DataLoader           loader(dataset, {.batch_size = 2});

    const Batch batch = *loader.begin();
    TT_CHECK(batch.inputs.shape() == Shape({2, 4}));
    TT_CHECK(batch.targets.shape() == Shape({2, 4}));
}

TENSORA_TEST(a_corpus_shorter_than_one_window_is_rejected) {
    const CharVocabulary vocabulary("abc");
    TT_REQUIRE_THROWS(TextDataset(vocabulary.encode_all("abc"), 3), Error);
    TT_REQUIRE_THROWS(TextDataset(vocabulary.encode_all("abc"), 0), Error);
}
