# GPT Model Benchmark Suite

This project provides a comprehensive benchmarking suite for evaluating various GPT models across multiple dimensions including reasoning, creativity, code generation, and more.

## Features

- Evaluates models across multiple dimensions:
  - Response time
  - Token efficiency
  - Reasoning capabilities
  - Creativity
  - Code quality
  - Consistency
  - Hallucination rate

- Generates detailed reports including:
  - Performance heatmaps
  - Comparative tables
  - Detailed JSON results

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your OpenAI API key:
```bash
OPENAI_API_KEY=your_api_key_here
```

3. Run the benchmark:
```bash
python model_benchmark.py
```

## Test Categories

The benchmark includes various test categories:

1. **Logical Reasoning**
   - Syllogistic reasoning
   - Mathematical problem-solving

2. **Creative Tasks**
   - Story generation
   - Poetry composition

3. **Code Generation**
   - Algorithm implementation
   - Bug finding and fixing

## Output

The benchmark generates several outputs in the `results` directory:
- `performance_heatmap.png`: Visual comparison of model performance
- `detailed_results.json`: Complete test results and metrics
- Console output with formatted tables

## Note

This benchmark suite is designed for future GPT models (2024-2025) and currently uses simulated results for demonstration purposes. The actual implementation will need to be updated once these models become available.

## Metrics Explained

- **Response Time**: Average time to generate responses
- **Token Count**: Efficiency in token usage
- **Reasoning Score**: Accuracy in logical and mathematical reasoning tasks
- **Creativity Score**: Quality and originality of creative outputs
- **Code Quality**: Correctness and efficiency of generated code
- **Consistency**: Reliability and reproducibility of responses
- **Hallucination Rate**: Frequency of factually incorrect information
