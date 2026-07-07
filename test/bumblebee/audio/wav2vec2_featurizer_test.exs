defmodule Bumblebee.Audio.Wav2Vec2FeaturizerTest do
  use ExUnit.Case, async: true

  import Bumblebee.TestHelpers

  describe "integration" do
    test "encodes audio" do
      assert {:ok, featurizer} = Bumblebee.load_featurizer({:hf, "facebook/wav2vec2-base-960h"})

      assert %Bumblebee.Audio.Wav2Vec2Featurizer{} = featurizer

      audio = Nx.sin(Nx.iota({100}, type: :f32))

      inputs = Bumblebee.apply_featurizer(featurizer, audio)

      assert Nx.shape(inputs["input_values"]) == {1, 100}

      assert_all_close(
        inputs["input_values"][[0, 0..7]],
        Nx.tensor([-0.0054, 1.1845, 1.2804, 0.1942, -1.0755, -1.3613, -0.4005, 0.9237])
      )
    end

    test "pads a batch of samples and returns attention mask" do
      assert {:ok, featurizer} = Bumblebee.load_featurizer({:hf, "facebook/wav2vec2-base-960h"})

      featurizer = Bumblebee.configure(featurizer, return_attention_mask: true)

      samples = [
        Nx.sin(Nx.iota({100}, type: :f32)),
        Nx.sin(Nx.iota({80}, type: :f32))
      ]

      inputs = Bumblebee.apply_featurizer(featurizer, samples)

      assert Nx.shape(inputs["input_values"]) == {2, 100}
      assert Nx.shape(inputs["attention_mask"]) == {2, 100}

      assert_equal(Nx.sum(inputs["attention_mask"], axes: [1]), Nx.tensor([100, 80]))
      assert_equal(inputs["input_values"][[1, 80..99]], Nx.broadcast(0.0, {20}))
    end
  end
end
