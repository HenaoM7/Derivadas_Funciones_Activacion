from src.tensors import (
    describe,
    matrix_example,
    rank3_tensor_example,
    reshape_and_transpose_example,
    scalar_example,
    vector_example,
)


def test_scalar_shape():
    shape, ndim = describe(scalar_example())
    assert shape == ()
    assert ndim == 0


def test_vector_shape():
    shape, ndim = describe(vector_example())
    assert shape == (8,)
    assert ndim == 1


def test_matrix_shape():
    shape, ndim = describe(matrix_example())
    assert shape == (2, 3)
    assert ndim == 2


def test_rank3_tensor_shape():
    shape, ndim = describe(rank3_tensor_example())
    assert shape == (4, 2, 3)
    assert ndim == 3


def test_reshape_and_transpose():
    result = reshape_and_transpose_example()
    assert result["original"].shape == (4, 2)
    assert result["reshaped_8x1"].shape == (8, 1)
    assert result["reshaped_2x4"].shape == (2, 4)
    assert result["transposed"].shape == (2, 4)
