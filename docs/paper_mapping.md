# Mapping the implementation to the reference literature

The project is organized around SDN load balancing and learning-based route selection. Use the provided papers to motivate the design, but distinguish paper methods from this implementation.

- **SDN load-balancing review:** supports background, problem framing, common metrics, and baseline comparisons. A review is not a direct source for claiming this simulator reproduces a particular experiment.
- **Dynamic load balancing using machine learning:** use as motivation for observing network state and selecting routes. Report this code's own topology, workload, reward and results explicitly.
- **Meta-reinforcement learning with Bayesian networks:** the current project contains Bayesian/context-related components, but the core actor–critic simulator does not establish a full reproduction of the paper's complete Meta-RL + Bayesian method. Describe extensions as inspired by the paper unless all required components and validation experiments are implemented.

Do not present configured link capacities, simulated results, or model performance as values from a paper unless directly supported by that paper. Maintain a separate table of paper-reported results and project-generated results.
