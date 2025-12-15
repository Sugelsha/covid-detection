class CosineAnnealingLearningRateSchedule():
    def __init__(self,n_epochs,n_cycles,lrate_max,verbose=0):
            self.epochs=n_epochs
            self.cycles=n_cycles
            self.lr_max=lrate_max
            self.lrate=list()
    def cosine_annealing(self,epoch,n_epochs,n_cycles,lrate_max):
            epochs_per_cycle=math.floor(n_epochs/n_cycles)
            cos_inner=(math.pi*(epoch%epochs_per_cycle))/(epochs_per_cycle)
            return lrate_max/2 * (math.cos(cos_inner)+1)
    def on_epoch_begin(self,epoch,logs=None):
            lr=self.consine_annealing(epoch,self.epochs,self.cycles,self.lr_max)
            self.lrates.append(lr)
            return lr
calrSchedule=CosineAnnealingLearningRateSchedule(n_epochs,n_cycles,learning_rate)
outputPath='./output/'
runID=args.name+'-lr'+str(learning_rate)
runPath=outputPath+runID
pathlib.Path(runPath).mkdir(parents=True,exists_ok=True)
with open(args.trainfile) as f:
    trainfiles=f.readlines()
with open(args.testfile) as f:
    testfiles=f.readlines()
generator=BalanceCovidDataset( data_dir=args.datadir,
                                                        csv_file=args.trainfile,
                                                        batch_size=batch_size,
                                                        input_shape=(args.input_aize,args.input_size),
                                                        covid_percent=args.covid_percent,
                                                        class_weights=[1.,1.,args.covid_weight],
                                                        top_percent=args.top_percent)
with tf.compat.v1.Session() as sess:
    tf.compat.v1.get_default_graph()
    saver=tf.compat.v1.train.import_meta_graph(os.path.join(args.weightspath,args.metaname))
    graph=tf.compat.v1.get_default_graph()

image_tensor=graph.get_tensor_by_name(args.in_tensorname)
label_tensor=graph.get_tensor_by_name(args.label_tensorname)
sample_weights=graph.get_tensor_by_name(args.weights_tensorname)
pred_tensor=graph.get_tensor_by_name(args.logit_tensorname)


loss_op=tf.reduce_mean(tf.compat.v1.nn.softmax_cross_entropy_with_logits_v2(
    logits=pred_tensor,labels=labels_tensor)*sample_weights)
    optimizer=tf.compat.v1.train.AdamOptimizer(learning_rate=learning_rate)
    train_op=optimizer.minimize(loss_op)

init=tf.compat.v1.global_variables_initializer()

sess.run(init)

saver.restore(sess,os.path.join(args.weightspath,args.ckptname))

saver.save(sess,os.path.join(runPath,'model'))

total_batch=len(generator)
progbar=tf.keras.utils.Progbar(total_batch)
for epoch in range(args.epochs):
    learning_rate=calrSchedule.on_epoch_begin(epoch)
    print("Epoch:",'%04d'%(epoch+1),"learning_rate=","{:.6f}".format(learning_rate))
    optimizer=tf.compat.v1.train.AdamOptimizer(learning_rate=learning_rate)
    train_op=optimizer.minimize(loss_op)

    init=tf.compat.vc1.global_variavles_initializer()
    sess.run(init)
    for i in range(total_batch):
        batch_x,batch_y,weights=next(generator)
        sess.run(train_op,feed_dict={image_tensor:batch_x,
                                     labels_tensor:batch_y,
                                     sample_weights:weights})
    progbar.update(i+1)

    if epoch%display_step==0:
            pred=sess.run(pred_tensor,feed_dict={image_tensor:batch_x})
            loss=sess.run(loss_op,feed_dict={pred_tensor:pred,
                                            lables_tensor:batch_y,
                                            sample_weights:weights})
if epoch!=0 and (epoch+1) % epochs_per_cycle==0:
    saver.save(sess,os.path.join(runPath,'model'),global_step=epoch+1,write_meta_graph=False)
    print('Saving Checkpoint at epoch{}'.format(epoch+1))