defmodule Bumblebee.Audio.Wav2Vec2Featurizer do
  alias Bumblebee.Shared

  options = [
    sampling_rate: [
      default: 16_000,
      doc: "the sampling rate at which the audio files should be digitally expressed in Hertz"
    ],
    normalize: [
      default: true,
      doc: "whether to apply zero-mean, unit-variance normalization to each sample"
    ],
    padding_value: [
      default: 0.0,
      doc: "the value used to pad the audio. Should correspond to silence"
    ],
    return_attention_mask: [
      default: false,
      doc: """
      whether to return the attention mask. Models with the `:group` feature extractor
      norm are trained without an attention mask, so it should not be used in that case
      """
    ]
  ]

  @moduledoc """
  Wav2Vec2 featurizer for audio data.

  ## Configuration

  #{Shared.options_doc(options)}
  """

  defstruct Shared.option_defaults(options)

  @behaviour Bumblebee.Featurizer
  @behaviour Bumblebee.Configurable

  @impl true
  def config(featurizer, opts) do
    Shared.put_config_attrs(featurizer, opts)
  end

  @impl true
  def process_input(featurizer, raw_samples) do
    samples =
      for sample <- List.wrap(raw_samples) do
        unless Nx.rank(sample) == 1 do
          raise ArgumentError,
                "expected sample to be a 1-rank tensor, got: #{Nx.rank(sample)}-rank"
        end

        if featurizer.normalize do
          mean = Nx.mean(sample)
          variance = Nx.variance(sample)
          Nx.divide(Nx.subtract(sample, mean), Nx.sqrt(Nx.add(variance, 1.0e-7)))
        else
          sample
        end
      end

    max_length = samples |> Enum.map(&Nx.axis_size(&1, 0)) |> Enum.max()

    input_values =
      samples
      |> Enum.map(fn sample ->
        pad_size = max_length - Nx.axis_size(sample, 0)
        Nx.pad(sample, featurizer.padding_value, [{0, pad_size, 0}])
      end)
      |> Nx.stack()

    inputs = %{"input_values" => input_values}

    if featurizer.return_attention_mask do
      attention_mask =
        samples
        |> Enum.map(fn sample ->
          length = Nx.axis_size(sample, 0)

          Nx.broadcast(1, {length})
          |> Nx.pad(0, [{0, max_length - length, 0}])
        end)
        |> Nx.stack()

      Map.put(inputs, "attention_mask", attention_mask)
    else
      inputs
    end
  end

  defimpl Bumblebee.HuggingFace.Transformers.Config do
    def load(featurizer, data) do
      import Shared.Converters

      opts =
        convert!(data,
          sampling_rate: {"sampling_rate", number()},
          normalize: {"do_normalize", boolean()},
          padding_value: {"padding_value", number()},
          return_attention_mask: {"return_attention_mask", boolean()}
        )

      @for.config(featurizer, opts)
    end
  end
end
