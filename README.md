This repository contains the core methodological implementation for the paper: "Spark-DL4J: An Empirical Engineering Study of JVM-Native Distributed Deep Learning..."
Note on Code Availability:
To strictly adhere to institutional confidentiality constraints regarding our underlying physical cluster routing and legacy orchestration scripts, this repository provides a representative, sanitized subset of the source code. It includes the exact hyperparameter configurations, the Spark tuning parameters, the custom TransferLearning graph generation, and the ParameterAveragingTrainingMaster setup (SPA mechanism) discussed in the manuscript.
#!/bin/bash

export HADOOP_CONF_DIR=/path/to/hadoop/conf
export SPARK_HOME=/path/to/spark


ND4J_EXECUTOR_OPTS="-XX:+UseG1GC -Dorg.bytedeco.javacpp.maxbytes=10G -Dorg.bytedeco.javacpp.maxphysicalbytes=14G"
ND4J_DRIVER_OPTS="-XX:+UseG1GC -Dorg.bytedeco.javacpp.maxbytes=8G -Dorg.bytedeco.javacpp.maxphysicalbytes=12G"

${SPARK_HOME}/bin/spark-submit \
  --master spark://<master-ip>:7077 \
  --deploy-mode client \
  --name "Spark-DL4J-Distributed-Training" \
  --class org.example.CIFAR10SparkDistributed \
  \
  `# --- 资源分配 (完美契合你论文中 Figure 7 & Figure 8 的结论) ---` \
  --driver-memory  \
  --executor-memory  \
  --executor-cores  \
  --total-executor-cores  \
  \

  --conf "spark.executor.extraJavaOptions=${ND4J_EXECUTOR_OPTS}" \
  --conf "spark.driver.extraJavaOptions=${ND4J_DRIVER_OPTS}" \

  --conf spark.serializer=org.apache.spark.serializer.KryoSerializer \
  --conf spark.kryo.registrator=org.nd4j.kryo.Nd4jRegistrator \
  --conf spark.kryoserializer.buffer.max=1024m \
  --conf spark.kryoserializer.buffer=128m \
 
  --conf spark.memory.fraction=0.8 \
  --conf spark.memory.storageFraction=0.3 \
  --conf spark.network.timeout=800s \
  --conf spark.executor.heartbeatInterval=60s \
  --conf spark.task.maxFailures=4 \
  --conf spark.rpc.message.maxSize=1024 \
  
