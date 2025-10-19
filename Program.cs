using System;
using System.Linq;
using System.Threading.Tasks;
using OpenAI.Embeddings;

class Program
{
    static async Task Main()
    {
        var apiKey = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
        if (string.IsNullOrEmpty(apiKey))
        {
            Console.WriteLine("Please set the OPENAI_API_KEY environment variable first.");
            return;
        }

        // Create embedding client
        var client = new EmbeddingClient("text-embedding-3-small", apiKey);

        // Example EarlyBird requirements
        string[] inputs =
        {
            "Customers can place breakfast orders via web interface.",
            "Packing clerks prepare and label customer orders.",
            "Delivery clerks calculate optimal delivery routes.",
            "Customers confirm delivery by entering password on smartphone.",
            "System sends expected payments to the payment service."
        };

        // Call the API
        var result = await client.GenerateEmbeddingsAsync(inputs);

        // ✅ Unwrap the actual embedding collection
        var embeddings = result.Value; // <-- The property 'Value' holds the actual data

        // Loop through embeddings
        for (int i = 0; i < embeddings.Count; i++)
        {
            // Convert to float array explicitly to avoid ReadOnlySpan ambiguities
            float[] vector = embeddings[i].ToFloats().ToArray();

            Console.WriteLine("Requirement {0}: {1}", i + 1, inputs[i]);
            Console.WriteLine("Embedding length: " + vector.Length);
            Console.WriteLine("First 5 values: " + string.Join(", ", vector.Take(5).Select(v => v.ToString("F4"))));
            Console.WriteLine();
        }
    }
}