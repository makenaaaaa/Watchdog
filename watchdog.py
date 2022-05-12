
# Import packages
import os
import cv2
import numpy as np
from picamera.array import PiRGBArray
from picamera import PiCamera
import tensorflow as tf
import argparse
import sys
import pwm_motor as motor
import time
import RPi.GPIO as GPIO
from time import sleep
import speech_recognition as sr
from gtts import gTTS

Motor_R1_Pin = 16
Motor_R2_Pin = 18
Motor_L1_Pin = 7
Motor_L2_Pin = 13
BTN_PIN = 11
t = 0.5
GPIO.setmode(GPIO.BOARD)
GPIO.setup(Motor_R1_Pin, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(Motor_R2_Pin, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(Motor_L1_Pin, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(Motor_L2_Pin, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(BTN_PIN, GPIO.IN)
previousStatus = None
GPIO.setup(22,GPIO.OUT)
servol = GPIO.PWM(22,50)

servol.start(0)

# Set up camera constants
#IM_WIDTH = 1280
#IM_HEIGHT = 720
IM_WIDTH = 640
# Use smaller resolution for
IM_HEIGHT = 480
# slightly faster framerate


# Select camera type (if user enters --usbcam when calling this script,
# a USB webcam will be used)
camera_type = 'usb'
parser = argparse.ArgumentParser()
parser.add_argument('--usbcam', help='Use a USB webcam instead of picamera',
                    action='store_true')
parser.add_argument('--picam', help='Use a picamera',
                    action='store_true')
args = parser.parse_args()
if args.usbcam:
    camera_type = 'usb'
if args.picam:
    camera_type = 'picamera'

# This is needed since the working directory is the object_detection folder.
sys.path.append('..')

# Import utilites
from utils import label_map_util
from utils import visualization_utils as vis_util


# Name of the directory containing the object detection module we're using
MODEL_NAME = 'ssdlite_mobilenet_v2_coco_2018_05_09'

# Grab path to current working directory
CWD_PATH = os.getcwd()

# Path to frozen detection graph .pb file, which contains the model that is used
# for object detection.
PATH_TO_CKPT = os.path.join(CWD_PATH,MODEL_NAME,'frozen_inference_graph.pb')

# Path to label map file
PATH_TO_LABELS = os.path.join(CWD_PATH,'data','mscoco_label_map.pbtxt')

# Number of classes the object detector can identify
NUM_CLASSES = 90

## Load the label map.
label_map = label_map_util.load_labelmap(PATH_TO_LABELS)
categories = label_map_util.convert_label_map_to_categories(label_map, max_num_classes=NUM_CLASSES, use_display_name=True)
category_index = label_map_util.create_category_index(categories)

# Load the Tensorflow model into memory.
detection_graph = tf.Graph()
with detection_graph.as_default():
    od_graph_def = tf.GraphDef()
    with tf.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
        serialized_graph = fid.read()
        od_graph_def.ParseFromString(serialized_graph)
        tf.import_graph_def(od_graph_def, name='')

    sess = tf.Session(graph=detection_graph)

# Define input and output tensors (i.e. data) for the object detection classifier

# Input tensor is the image
image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')

# Output tensors are the detection boxes, scores, and classes
# Each box represents a part of the image where a particular object was detected
detection_boxes = detection_graph.get_tensor_by_name('detection_boxes:0')

# Each score represents level of confidence for each of the objects.
# The score is shown on the result image, together with the class label.
detection_scores = detection_graph.get_tensor_by_name('detection_scores:0')
detection_classes = detection_graph.get_tensor_by_name('detection_classes:0')

# Number of objects detected
num_detections = detection_graph.get_tensor_by_name('num_detections:0')

# Initialize frame rate calculation
frame_rate_calc = 1
freq = cv2.getTickFrequency()
font = cv2.FONT_HERSHEY_SIMPLEX


count = 0
WAIT_TIME = 0.2
previousTime = time.time()

def ButtonPressed(btn):
    global count
    count = count + 1
        
GPIO.add_event_detect(BTN_PIN, GPIO.FALLING, ButtonPressed, 200)

### USB webcam ###
if camera_type == 'usb':
    # Initialize USB webcam feed
    camera = cv2.VideoCapture(0, cv2.CAP_V4L)
    ret = camera.set(3,IM_WIDTH)
    ret = camera.set(4,IM_HEIGHT)

    while(True):
        # t1 = cv2.getTickCount()

        # Acquire frame and expand frame dimensions to have shape: [1, None, None, 3]
        # i.e. a single-column array, where each item in the column has the pixel RGB value
        ret, frame = camera.read()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_expanded = np.expand_dims(frame_rgb, axis=0)

        # Perform the actual detection by running the model with the image as input
        (boxes, scores, classes, num) = sess.run(
            [detection_boxes, detection_scores, detection_classes, num_detections],
            feed_dict={image_tensor: frame_expanded})

        # Draw the results of the detection (aka 'visulaize the results')
        vis_util.visualize_boxes_and_labels_on_image_array(
            frame,
            np.squeeze(boxes),
            np.squeeze(classes).astype(np.int32),
            np.squeeze(scores),
            category_index,
            use_normalized_coordinates=True,
            line_thickness=3,
            min_score_thresh=0.01)
        # print(boxes[0][:10])
        # print(np.squeeze(classes))
        # print(np.squeeze(scores))
        # print(category_index)
        cs = np.squeeze(classes).astype(np.int32)
        sc = np.squeeze(scores)
        duty =2
        if count % 3 == 0:
            tts = gTTS(text='Woof', lang='en-US')
            tts.save('1_tw.mp3')
            os.system('omxplayer -o local -p 1_tw.mp3 > /dev/null 2>&1')

            for i in range(int(num[0])):
                if cs[i] == 18 and sc[i] > 0.4:#dog
                    #13 stop sign
                    cx = (boxes[0][i][1] + boxes[0][i][3]) / 2
                    cy = (boxes[0][i][0] + boxes[0][i][2]) / 2
                    frame = cv2.circle(frame, (int(cx*IM_WIDTH),int(cy*IM_HEIGHT)), radius=5, color=(0,0,255), thickness=-1)
                    os.system('omxplayer -o local -p happy_dog.mp3 > /dev/null 2>&1')
                    break
                elif cs[i] == 17 and sc[i] > 0.4: #cat
                    cx = (boxes[0][i][1] + boxes[0][i][3]) / 2
                    cy = (boxes[0][i][0] + boxes[0][i][2]) / 2
                    frame = cv2.circle(frame, (int(cx*IM_WIDTH),int(cy*IM_HEIGHT)), radius=5, color=(0,0,255), thickness=-1)
                    os.system('omxplayer -o local -p angry_dog.mp3 > /dev/null 2>&1')
                    break
                elif (cs[i] == 51 or cs[i] == 47) and sc[i] > 0.4: #bowl
                    #13 stop sign
                    cx = (boxes[0][i][1] + boxes[0][i][3]) / 2
                    cy = (boxes[0][i][0] + boxes[0][i][2]) / 2
                    frame = cv2.circle(frame, (int(cx*IM_WIDTH),int(cy*IM_HEIGHT)), radius=5, color=(0,0,255), thickness=-1)
                    os.system('omxplayer -o local -p happy_dog.mp3 > /dev/null 2>&1')
                    while abs(boxes[0][i][1]-boxes[0][i][3])*abs(boxes[0][i][0]-boxes[0][i][2])<IM_WIDTH*IM_HEIGHT:
                        motor.forward()
                        if sc[i] >0.4:
                            motor.stop()
                    break
                
            # All the results have been drawn on the frame, so it's time to display it.
            cv2.imshow('Object detector', frame)
        
        elif count % 3 == 1:
            tts = gTTS(text='woof ball', lang='en-US')
            tts.save('2_tw.mp3')
            os.system('omxplayer -o local -p 2_tw.mp3 > /dev/null 2>&1')

            for i in range(int(num[0])):
                if (cs[i] == 86 or cs[i] == 37 or cs[i] == 33 or cs[i] == 31) and sc[i] >0.4: #vase
                    cx = (boxes[0][i][1] + boxes[0][i][3]) / 2
                    cy = (boxes[0][i][0] + boxes[0][i][2]) / 2
                    frame = cv2.circle(frame, (int(cx*IM_WIDTH),int(cy*IM_HEIGHT)), radius=5, color=(0,0,255), thickness=-1)
                    labelS = (((boxes[0][i][3] - boxes[0][i][1]) ** 2) + ((boxes[0][i][2] - boxes[0][i][0]) ** 2)) ** 0.5
                    os.system('omxplayer -o local -p happy_dog.mp3 > /dev/null 2>&1')
                    
                    servol.start(0)
                    
                    if labelS >= 0.485:
                        motor.stop()
                        #motor.turnBall()
                        servol.ChangeDutyCycle(12)
                        time.sleep(1)
                        servol.ChangeDutyCycle(2)
                        time.sleep(1)
                        servol.ChangeDutyCycle(0)
                        print("S")
                    elif labelS >= 0.44 and labelS < 0.485:
                        motor.forward()
                        motor.turnBall()
                        servol.ChangeDutyCycle(12)
                        time.sleep(1)
                        servol.ChangeDutyCycle(2)
                        time.sleep(1)
                        servol.ChangeDutyCycle(0)
                        print("FR")
                    elif cx < 0.35:
                        motor.turnLeft()
                        print("L")
                    elif cx > 0.65:
                        motor.turnRight()
                        print("R")
                    elif labelS < 0.44:
                        motor.forward()
                        print("F")
                    print(labelS)
                    
                    servol.stop()
                    time.sleep(10)  
                    break;     
            # All the results have been drawn on the frame, so it's time to display it.
            cv2.imshow('Object detector', frame)
                
        elif count % 3 == 2:
            tts = gTTS(text='woof alarm', lang='en-US')
            tts.save('3_tw.mp3')
            os.system('omxplayer -o local -p 3_tw.mp3 > /dev/null 2>&1')
            for i in range(int(num[0])):
                if cs[i] == 1 and sc[i] > 0.4: #people
                    cx = (boxes[0][i][1] + boxes[0][i][3]) / 2
                    cy = (boxes[0][i][0] + boxes[0][i][2]) / 2
                    frame = cv2.circle(frame, (int(cx*IM_WIDTH),int(cy*IM_HEIGHT)), radius=5, color=(0,0,255), thickness=-1)
                    os.system('omxplayer -o local -p angry_dog.mp3 > /dev/null 2>&1')
                    os.system('omxplayer -o local -p angry_dog.mp3 > /dev/null 2>&1')
                    os.system('omxplayer -o local -p angry_dog.mp3 > /dev/null 2>&1')
                    os.system('omxplayer -o local -p angry_dog.mp3 > /dev/null 2>&1')
                    os.system('omxplayer -o local -p angry_dog.mp3 > /dev/null 2>&1')

                else:
                    motor.forward()
                    motor.forward()
                    motor.forward()
                    motor.backward()
                    motor.backward()
                    motor.backward()
                    motor.turnRight()
                    motor.turnRight()
                    motor.turnRight()
            # All the results have been drawn on the frame, so it's time to display it.
            cv2.imshow('Object detector', frame)

        # Press 'q' to quit
        if cv2.waitKey(1) == ord('q'):
            break
motor.cleanup()
camera.release()
cv2.destroyAllWindows()

