package org.example;

import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.storage.StorageLevel;
import org.deeplearning4j.datasets.fetchers.DataSetType;
import org.deeplearning4j.datasets.iterator.impl.Cifar10DataSetIterator;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.GradientNormalization;
import org.deeplearning4j.nn.conf.WorkspaceMode;
import org.deeplearning4j.nn.conf.layers.ConvolutionLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.spark.api.TrainingMaster;
import org.deeplearning4j.spark.impl.graph.SparkComputationGraph;
import org.deeplearning4j.spark.impl.paramavg.ParameterAveragingTrainingMaster;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;

public class CIFAR10SparkDistributed {
    protected static final Logger log = LoggerFactory.getLogger(CIFAR10SparkDistributed.class);
    
    // 用于存储每轮训练结果的数据结构
    static class EpochResult {
        int epoch;
        double accuracy;
        double precision;
        double recall;
        double f1;
        double timeSeconds;
        double evalTimeSeconds;
        
        public EpochResult(int epoch, double accuracy, double precision, double recall, double f1, double timeSeconds, double evalTimeSeconds) {
            this.epoch = epoch;
            this.accuracy = accuracy;
            this.precision = precision;
            this.recall = recall;
            this.f1 = f1;
            this.timeSeconds = timeSeconds;
            this.evalTimeSeconds = evalTimeSeconds;
        }
    }

    private static final String DATA_HOME = ;
    private static final String RESULT_PATH_BASE = ;
    private static int height = 224;
    private static int width = 224;
    private static int batchSize = ;
    private static long seed = ;
    private static int epochs = ;
    private static double learningRate = ;
    
    // Spark分布式训练参数
    private static int averagingFrequency = ; // 每5个mini-batch进行一次参数平均
    private static int workerPrefetchNumBatches = ; // 工作节点预取批次数

    public static void main(String[] args) throws Exception {
        // 配置Hadoop使用本地文件系统
        System.setProperty("fs.defaultFS", "file:///");
        System.setProperty("fs.default.name", "file:///");
        System.setProperty("hadoop.home.dir", "/tmp/hadoop");
        System.setProperty("hadoop.tmp.dir", "/tmp/hadoop/tmp");
        
        // 1. 配置Spark
        SparkConf sparkConf = new SparkConf()
                .setAppName("CIFAR10-DL4J-Distributed-Training")
                .setMaster("spark://master:7077") // 本地测试，生产环境改为 "spark://master:7077"
                .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
                .set("spark.kryo.registrator", "org.nd4j.kryo.Nd4jRegistrator")
                .set("spark.sql.adaptive.enabled", "true")
                .set("spark.sql.adaptive.coalescePartitions.enabled", "true")
                .set("spark.default.parallelism", "72") // 限制并行度
                .set("spark.sql.shuffle.partitions", "2")
                .set("spark.executor.memoryFraction", "0.8")
                .set("spark.storage.memoryFraction", "0.3") // 减少存储内存占用
                // 增加Kryo序列化器缓冲区大小以避免Buffer overflow
                .set("spark.kryoserializer.buffer.max", "512m")
                .set("spark.kryoserializer.buffer", "64m")
                // 强制使用本地文件系统
                .set("spark.sql.warehouse.dir", "file:///tmp/spark-warehouse")
                .set("spark.hadoop.fs.defaultFS", "file:///")
                .set("spark.hadoop.fs.default.name", "file:///");
        JavaSparkContext sc = new JavaSparkContext(sparkConf);
        
        try {
            log.info("开始Spark分布式训练...");
            
            // 2. 准备数据集
            log.info("准备训练数据集...");
            JavaRDD<DataSet> trainData = prepareTrainingData(sc);
            // 数据已在prepareTrainingData方法中持久化，无需重复调用cache()
            log.info("训练数据集大小: {}", trainData.count());
            
            log.info("准备测试数据集...");
            JavaRDD<DataSet> testData = prepareTestData(sc);
            // 数据已在prepareTestData方法中持久化，无需重复调用cache()
            log.info("测试数据集大小: {}", testData.count());
            
            // 3. 加载预训练模型
            log.info("加载预训练模型...");
            ComputationGraph baseModel = loadPretrainedModel();
            
            // 4. 配置分布式训练
            TrainingMaster trainingMaster = new ParameterAveragingTrainingMaster.Builder(batchSize)
                    .averagingFrequency()
                    .workerPrefetchNumBatches() // 禁用预取以节省内存
                    .batchSizePerWorker() // 减少每个worker的批次大小
                    .build();
            
            // 5. 创建Spark计算图
            SparkComputationGraph sparkNet = new SparkComputationGraph(sc, baseModel, trainingMaster);
            
            // 6. 分布式训练循环
            log.info("开始分布式训练，共 {} 轮...", epochs);
            
            // 记录总训练开始时间
            long totalStartTime = System.currentTimeMillis();
            
            // 存储每轮训练结果
            List<EpochResult> epochResults = new ArrayList<>();
            double bestAccuracy = 0.0;
            
            for (int epoch = 0; epoch < epochs; epoch++) {
                log.info("\n=== 开始第 {} 轮分布式训练 ===", epoch + 1);
                
                long epochStartTime = System.currentTimeMillis();
                
                // 训练一轮
                sparkNet.fit(trainData);
                
                long epochEndTime = System.currentTimeMillis();
                double epochTimeSeconds = (epochEndTime - epochStartTime) / 1000.0;
                log.info("第 {} 轮训练完成，耗时: {} 秒", epoch + 1, String.format("%.2f", epochTimeSeconds));
                
                // 在训练循环中添加内存清理
                if ((epoch + 1) % 2 == 0) { // 每2轮进行内存清理
                    System.gc(); // 强制垃圾回收

                    Nd4j.getWorkspaceManager().destroyAllWorkspacesForCurrentThread();
                    
                    Runtime runtime = Runtime.getRuntime();
                    long usedMemory = runtime.totalMemory() - runtime.freeMemory();
                    log.info("当前内存使用: {} MB", (usedMemory / 1024 / 1024));
                }
                
                // 每轮都进行评估并记录结果
                EpochResult result = evaluateModelWithResult(sparkNet, testData, epoch + 1, epochTimeSeconds);
                if (result != null) {
                    epochResults.add(result);
                    
                    // 保存最佳模型
                    if (result.accuracy > bestAccuracy) {
                        bestAccuracy = result.accuracy;
                        saveBestModel(sparkNet.getNetwork(), epoch + 1, result.accuracy);
                    }
                } else {

                    epochResults.add(new EpochResult(epoch + 1, 0.0, 0.0, 0.0, 0.0, epochTimeSeconds, 0.0));
                }
                

                if ((epoch + 1) % 5 == 0) {
                    saveCheckpoint(sparkNet.getNetwork(), epoch + 1);
                }
            }
            
            // 7. 计算总训练时间并保存结果
            long totalEndTime = System.currentTimeMillis();
            double totalTimeSeconds = (totalEndTime - totalStartTime) / 1000.0;
            double totalTimeMinutes = totalTimeSeconds / 60.0;
            
            log.info("总训练时间: {} 秒 ({} 分钟)", String.format("%.2f", totalTimeSeconds), String.format("%.2f", totalTimeMinutes));
            
            // 保存训练结果到CSV和报告
            saveTrainingResults(epochResults, totalTimeSeconds, totalTimeMinutes, bestAccuracy, totalStartTime);
            
            // 8. 保存最终模型
            log.info("保存最终模型...");
            ComputationGraph finalModel = sparkNet.getNetwork();
            String finalModelPath = RESULT_PATH_BASE + "/darknet19_model_final.zip";
            finalModel.save(new File(finalModelPath), true);
            log.info("模型已保存到: {}", finalModelPath);

        } finally {
            sc.close();
        }
    }

    /**
     * 准备训练数据RDD - 使用本地数据集
     */
    private static JavaRDD<DataSet> prepareTrainingData(JavaSparkContext sc) throws Exception {
        int smallBatchSize =8 ;
        

        
        Cifar10DataSetIterator trainIterator = new Cifar10DataSetIterator(
                smallBatchSize, new int[]{height, width}, DataSetType.TRAIN, null, seed);
        
        List<DataSet> trainDataList = new ArrayList<>();
        int maxBatches = 100;
        int batchCount = 0;
        
        while (trainIterator.hasNext() && batchCount < maxBatches) {
            DataSet batch = trainIterator.next();
            trainDataList.add(batch);
            batchCount++;
        
            if (batchCount % 10 == 0) {
                Runtime runtime = Runtime.getRuntime();
                long usedMemory = runtime.totalMemory() - runtime.freeMemory();
                log.info("已加载 {} 个批次，内存使用: {} MB", batchCount, usedMemory / 1024 / 1024);
            }
        }
        
        log.info("从本地路径 {} 总共加载了 {} 个训练批次", DATA_HOME, trainDataList.size());
        
        JavaRDD<DataSet> trainRDD = sc.parallelize(trainDataList, sc.defaultParallelism() * 4);
        return trainRDD.persist(StorageLevel.MEMORY_AND_DISK_SER());
    }

    /**
     * 准备测试数据RDD - 使用本地数据集
     */
    private static JavaRDD<DataSet> prepareTestData(JavaSparkContext sc) throws Exception {
        int smallBatchSize = 8;


        Cifar10DataSetIterator testIterator = new Cifar10DataSetIterator(
                smallBatchSize, new int[]{height, width}, DataSetType.TEST, null, seed);
        
        List<DataSet> testDataList = new ArrayList<>();
        int maxBatches = 50;
        int batchCount = 0;
        
        while (testIterator.hasNext() && batchCount < maxBatches) {
            testDataList.add(testIterator.next());
            batchCount++;
        }
        
        log.info("从本地路径 {} 总共加载了 {} 个测试批次", DATA_HOME, testDataList.size());
        
        return sc.parallelize(testDataList, sc.defaultParallelism() * 2)
                 .persist(StorageLevel.MEMORY_AND_DISK_SER());
    }

    /**
     * 加载预训练模型
     */
    private static ComputationGraph loadPretrainedModel() throws Exception {
        ComputationGraph baseModel = ModelSerializer.restoreComputationGraph(new File(modelFileName));

        // 1. 精简微调配置
        FineTuneConfiguration fineTuneConf = new FineTuneConfiguration.Builder()
                .seed(seed)
                .updater(new Adam(learningRate)) // 简化 Adam 实例化
                .l2(1e-5)
                .trainingWorkspaceMode(WorkspaceMode.ENABLED)
                .inferenceWorkspaceMode(WorkspaceMode.ENABLED)
                .build();

        // 2. 构建迁移学习模型（保持链式调用紧凑）
        ComputationGraph model = new TransferLearning.GraphBuilder(baseModel)
                .fineTuneConfiguration(fineTuneConf)
                .addLayer("fc1000", new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                        .nIn(1000).nOut(10).activation(Activation.SOFTMAX).build(), "globalpooling")
                .setOutputs("fc1000")
                .build();

        log.info("模型结构:\n{}", model.summary());
        return model;
    }


    