defmodule Bumblebee.Audio.Wav2Vec2Test do
  use ExUnit.Case, async: true

  import Bumblebee.TestHelpers

  @moduletag model_test_tags()

  test ":base" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-Wav2Vec2Model"})

    assert %Bumblebee.Audio.Wav2Vec2{architecture: :base} = spec

    inputs = %{
      "input_values" => Nx.sin(Nx.iota({1, 8000}, type: :f32))
    }

    outputs = Axon.predict(model, params, inputs)

    assert Nx.shape(outputs.hidden_state) == {1, 123, 16}

    assert_all_close(
      outputs.hidden_state[[.., 1..3, 1..3]],
      Nx.tensor([
        [[0.9483, 0.2479, 1.1406], [0.1472, -0.3183, 0.3795], [-2.0051, 0.0223, -0.0734]]
      ])
    )
  end

  test ":for_ctc" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-Wav2Vec2ForCTC"})

    assert %Bumblebee.Audio.Wav2Vec2{architecture: :for_ctc} = spec

    inputs = %{
      "input_values" => Nx.sin(Nx.iota({1, 8000}, type: :f32))
    }

    outputs = Axon.predict(model, params, inputs)

    assert Nx.shape(outputs.logits) == {1, 123, 32}

    assert_all_close(
      outputs.logits[[.., 1..3, 1..3]],
      Nx.tensor([
        [[-0.0072, 0.0290, 0.0076], [-0.0349, 0.0065, -0.1498], [-0.0358, -0.0583, -0.0943]]
      ])
    )
  end

  test ":for_ctc with attention mask" do
    assert {:ok, %{model: model, params: params, spec: _spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-Wav2Vec2ForCTC"})

    attention_mask =
      Nx.concatenate([Nx.broadcast(1, {1, 4000}), Nx.broadcast(0, {1, 4000})], axis: 1)

    inputs = %{
      "input_values" =>
        Nx.multiply(Nx.sin(Nx.iota({1, 8000}, type: :f32)), attention_mask),
      "attention_mask" => attention_mask
    }

    outputs = Axon.predict(model, params, inputs)

    assert Nx.shape(outputs.logits) == {1, 123, 32}

    assert_all_close(
      outputs.logits[[.., 1..3, 1..3]],
      Nx.tensor([
        [[-0.0064, 0.0254, 0.0068], [-0.0302, 0.0065, -0.1468], [-0.0048, -0.0423, -0.1032]]
      ])
    )
  end
end
