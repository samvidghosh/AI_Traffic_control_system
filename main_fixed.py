import random
import math
import time
import threading
import pygame
import sys
import os
import torch
import numpy as np
import cv2

# Default values of signal times
defaultRed = 150
defaultYellow = 5
defaultGreen = 20
defaultMinimum = 10
defaultMaximum = 60

signals = []
noOfSignals = 4
simTime = float('inf')  # run indefinitely
timeElapsed = 0

currentGreen = 0   # Indicates which signal is green
nextGreen = (currentGreen+1)%noOfSignals
currentYellow = 0   # Indicates whether yellow signal is on or off 

# Average times for vehicles to pass the intersection
carTime = 2
bikeTime = 1
rickshawTime = 2.25 
busTime = 2.5
truckTime = 2.5

# Speeds of vehicles
speeds = {'car':2.25, 'bus':1.8, 'truck':1.8, 'rickshaw':2, 'bike':2.5}

# Coordinates of start positions for vehicles by direction and lane
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'rickshaw', 4:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# Coordinates of signal image, timer, and vehicle count
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]
vehicleCountCoods = [(480,210),(880,210),(880,550),(480,550)]
vehicleCountTexts = ["0", "0", "0", "0"]

# Coordinates of stop lines
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops = {'right': [580,580,580], 'down': [320,320,320], 'left': [810,810,810], 'up': [545,545,545]}

mid = {'right': {'x':705, 'y':445}, 'down': {'x':695, 'y':450}, 'left': {'x':695, 'y':425}, 'up': {'x':695, 'y':400}}
rotationAngle = 3

# Gap between vehicles
gap = 15    # stopping gap
gap2 = 15   # moving gap

# Global control variables
simulation_running = True
signal_timer = 0

pygame.init()
clock = pygame.time.Clock()
FPS = 30

simulation = pygame.sprite.Group()

# Load YOLOv5 model with error handling
model = None
try:
    model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True, trust_repo=True)
    model.classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
    model.conf = 0.3  # confidence threshold
    print("YOLO model loaded successfully")
except Exception as e:
    print(f"Warning: Could not load YOLO model: {e}")
    print("Simulation will continue without AI detection")

class TrafficSignal:
    def __init__(self, red, yellow, green, minimum, maximum):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.minimum = minimum
        self.maximum = maximum
        self.signalText = "30"
        self.totalGreenTime = 0

class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction, will_turn):
        pygame.sprite.Sprite.__init__(self)
        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction = direction
        self.x = x[direction][lane]
        self.y = y[direction][lane]
        self.crossed = 0
        self.willTurn = will_turn
        self.turned = 0
        self.rotateAngle = 0
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        
        # Create simple colored rectangles instead of loading images
        self.width = 40 if vehicleClass in ['bus', 'truck'] else 30
        self.height = 20 if vehicleClass in ['bus', 'truck'] else 15
        
        # Create surface for vehicle
        self.originalImage = pygame.Surface((self.width, self.height))
        colors = {
            'car': (255, 0, 0),      # Red
            'bus': (0, 0, 255),      # Blue  
            'truck': (0, 255, 0),    # Green
            'rickshaw': (255, 255, 0), # Yellow
            'bike': (255, 0, 255)    # Magenta
        }
        self.originalImage.fill(colors.get(vehicleClass, (255, 255, 255)))
        self.currentImage = self.originalImage.copy()

        # Calculate stop positions
        if(direction=='right'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().width - gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap    
            x[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif(direction=='left'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].currentImage.get_rect().width + gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap
            x[direction][lane] += temp
            stops[direction][lane] += temp
        elif(direction=='down'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().height - gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif(direction=='up'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].currentImage.get_rect().height + gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane] += temp
            stops[direction][lane] += temp
        simulation.add(self)

    def move(self):
        if(self.direction=='right'):
            if(self.crossed==0 and self.x+self.currentImage.get_rect().width>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.x+self.currentImage.get_rect().width<mid[self.direction]['x']):
                    if((self.x+self.currentImage.get_rect().width<=self.stop or (currentGreen==0 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.x += self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 2
                        self.y += 1.8
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2)):
                            self.y += self.speed
            else: 
                if((self.x+self.currentImage.get_rect().width<=self.stop or self.crossed == 1 or (currentGreen==0 and currentYellow==0)) and (self.index==0 or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.x += self.speed

        elif(self.direction=='down'):
            if(self.crossed==0 and self.y+self.currentImage.get_rect().height>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.y+self.currentImage.get_rect().height<mid[self.direction]['y']):
                    if((self.y+self.currentImage.get_rect().height<=self.stop or (currentGreen==1 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.y += self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 2.5
                        self.y += 2
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or self.y<(vehicles[self.direction][self.lane][self.index-1].y - gap2)):
                            self.x -= self.speed
            else: 
                if((self.y+self.currentImage.get_rect().height<=self.stop or self.crossed == 1 or (currentGreen==1 and currentYellow==0)) and (self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.y += self.speed
            
        elif(self.direction=='left'):
            if(self.crossed==0 and self.x<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.x>mid[self.direction]['x']):
                    if((self.x>=self.stop or (currentGreen==2 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.x -= self.speed
                else: 
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 1.8
                        self.y -= 2.5
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height +  gap2) or self.x>(vehicles[self.direction][self.lane][self.index-1].x + gap2)):
                            self.y -= self.speed
            else: 
                if((self.x>=self.stop or self.crossed == 1 or (currentGreen==2 and currentYellow==0)) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.x -= self.speed    
        elif(self.direction=='up'):
            if(self.crossed==0 and self.y<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.y>mid[self.direction]['y']):
                    if((self.y>=self.stop or (currentGreen==3 and currentYellow==0) or self.crossed == 1) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height +  gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):
                        self.y -= self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 1
                        self.y -= 1
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.x<(vehicles[self.direction][self.lane][self.index-1].x - vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width - gap2) or self.y>(vehicles[self.direction][self.lane][self.index-1].y + gap2)):
                            self.x += self.speed
            else: 
                if((self.y>=self.stop or self.crossed == 1 or (currentGreen==3 and currentYellow==0)) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height + gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.y -= self.speed

# Initialize signals
def initialize():
    global signals
    signals.clear()  # Clear existing signals
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red+ts1.yellow+ts1.green, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts4)

# Vehicle detection function (AI input)
def detect_vehicles_waiting(direction):
    count = 0
    for lane in range(3):
        for vehicle in vehicles[direction][lane]:
            if vehicle.crossed == 0:
                if direction == 'right' and vehicle.x + vehicle.currentImage.get_rect().width < stopLines[direction]:
                    count += 1
                elif direction == 'left' and vehicle.x > stopLines[direction]:
                    count += 1
                elif direction == 'up' and vehicle.y > stopLines[direction]:
                    count += 1
                elif direction == 'down' and vehicle.y + vehicle.currentImage.get_rect().height < stopLines[direction]:
                    count += 1
    return count

# AI-based green time adjustment
def ai_set_green_time():
    global currentGreen, nextGreen, signals

    next_direction = directionNumbers[nextGreen]
    waiting_vehicles = detect_vehicles_waiting(next_direction)

    green_time = waiting_vehicles * 5
    if green_time < defaultMinimum:
        green_time = defaultMinimum
    elif green_time > defaultMaximum:
        green_time = defaultMaximum

    print(f"AI detected {waiting_vehicles} vehicles waiting at {next_direction}, setting green time to {green_time}s")
    signals[nextGreen].green = green_time

# Fixed signal management without recursion
def update_signals():
    global currentGreen, currentYellow, nextGreen, signal_timer
    
    if signals[currentGreen].green > 0:
        signals[currentGreen].green -= 1/FPS  # Decrease based on frame rate
        if signals[(currentGreen+1)%(noOfSignals)].red <= 5 and signals[(currentGreen+1)%(noOfSignals)].red > 4.9:
            # Run AI detection in separate thread
            if model is not None:
                thread = threading.Thread(target=ai_set_green_time, daemon=True)
                thread.start()
    elif currentYellow == 0:
        # Switch to yellow
        currentYellow = 1
        vehicleCountTexts[currentGreen] = "0"
        for i in range(0,3):
            stops[directionNumbers[currentGreen]][i] = defaultStop[directionNumbers[currentGreen]]
            for vehicle in vehicles[directionNumbers[currentGreen]][i]:
                vehicle.stop = defaultStop[directionNumbers[currentGreen]]
    elif signals[currentGreen].yellow > 0:
        signals[currentGreen].yellow -= 1/FPS
    else:
        # Switch to next signal
        currentYellow = 0
        signals[currentGreen].green = defaultGreen
        signals[currentGreen].yellow = defaultYellow
        signals[currentGreen].red = defaultRed
        currentGreen = nextGreen
        nextGreen = (currentGreen+1)%noOfSignals
        signals[nextGreen].red = signals[currentGreen].yellow+signals[currentGreen].green
    
    # Update red timers for other signals
    for i in range(noOfSignals):
        if i != currentGreen and signals[i].red > 0:
            signals[i].red -= 1/FPS

# Generate random vehicles
def generate_vehicles():
    if random.random() < 0.02:  # 2% chance per frame
        direction_num = random.randint(0, 3)
        lane = random.randint(0, 2)
        vehicle_type = random.choice(list(vehicleTypes.values()))
        will_turn = random.choice([0, 1])
        
        # Only create vehicle if there's space
        direction = directionNumbers[direction_num]
        if len(vehicles[direction][lane]) == 0 or \
           (direction in ['right', 'left'] and abs(vehicles[direction][lane][-1].x - x[direction][lane]) > 50) or \
           (direction in ['up', 'down'] and abs(vehicles[direction][lane][-1].y - y[direction][lane]) > 50):
            Vehicle(lane, vehicle_type, direction_num, direction, will_turn)

# Draw roads and intersection
def draw_roads(screen):
    # Draw grass background
    screen.fill((34, 139, 34))  # Forest green
    
    # Draw roads
    road_color = (64, 64, 64)  # Dark gray
    pygame.draw.rect(screen, road_color, (0, 330, 1400, 140))  # Horizontal road
    pygame.draw.rect(screen, road_color, (580, 0, 140, 800))   # Vertical road
    
    # Draw intersection
    pygame.draw.rect(screen, road_color, (580, 330, 140, 140))
    
    # Draw lane markings
    marking_color = (255, 255, 255)  # White
    # Horizontal road markings
    for i in range(0, 1400, 40):
        pygame.draw.rect(screen, marking_color, (i, 395, 20, 5))
        pygame.draw.rect(screen, marking_color, (i, 405, 20, 5))
    
    # Vertical road markings  
    for i in range(0, 800, 40):
        pygame.draw.rect(screen, marking_color, (645, i, 5, 20))
        pygame.draw.rect(screen, marking_color, (655, i, 5, 20))

# Main Simulation with Pygame
def runSimulation():
    global timeElapsed, simulation_running
    
    try:
        screen = pygame.display.set_mode((1400, 800))
        pygame.display.set_caption("AI Smart Traffic Management System")
        
        initialize()
        
        # Font for text
        font = pygame.font.Font(None, 36)
        
        frame_count = 0
        
        running = True
        while running and timeElapsed < simTime and simulation_running:
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    simulation_running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                        simulation_running = False

            # Update simulation
            update_signals()
            generate_vehicles()
            
            # Draw everything
            draw_roads(screen)
            
            # Draw traffic signals
            for i in range(noOfSignals):
                color = (255, 0, 0)  # Red
                if i == currentGreen and currentYellow == 0:
                    color = (0, 255, 0)  # Green
                elif i == currentGreen and currentYellow == 1:
                    color = (255, 255, 0)  # Yellow
                pygame.draw.circle(screen, color, signalCoods[i], 25)
                
                # Draw signal timers
                if i == currentGreen:
                    if currentYellow == 0:
                        time_text = font.render(f"G: {int(signals[i].green)}", True, (255, 255, 255))
                    else:
                        time_text = font.render(f"Y: {int(signals[i].yellow)}", True, (255, 255, 255))
                else:
                    time_text = font.render(f"R: {int(signals[i].red)}", True, (255, 255, 255))
                screen.blit(time_text, signalTimerCoods[i])

            # Move and draw vehicles
            for vehicle_sprite in simulation:
                vehicle_sprite.move()
                screen.blit(vehicle_sprite.currentImage, (vehicle_sprite.x, vehicle_sprite.y))
                
                # Remove vehicles that are off-screen
                if (vehicle_sprite.x < -100 or vehicle_sprite.x > 1500 or 
                    vehicle_sprite.y < -100 or vehicle_sprite.y > 900):
                    vehicle_sprite.kill()
                    # Remove from vehicles dict
                    for direction in vehicles:
                        for lane in [0, 1, 2]:
                            if vehicle_sprite in vehicles[direction][lane]:
                                vehicles[direction][lane].remove(vehicle_sprite)

            # Draw info
            info_text = font.render(f"Time: {int(timeElapsed/FPS)}s | Press ESC to exit", True, (255, 255, 255))
            screen.blit(info_text, (10, 10))
            
            # Draw vehicle counts
            for i, direction in enumerate(['right', 'down', 'left', 'up']):
                count = sum(len(vehicles[direction][lane]) for lane in [0, 1, 2])
                count_text = font.render(f"{direction.capitalize()}: {count}", True, (255, 255, 255))
                screen.blit(count_text, (10, 50 + i * 30))

            pygame.display.flip()
            clock.tick(FPS)
            timeElapsed += 1
            frame_count += 1

    except Exception as e:
        print(f"Simulation error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        pygame.quit()
        print("Simulation ended")

if __name__ == "__main__":
    print("Starting AI Smart Traffic Management System")
    print("Press ESC or close window to exit")
    try:
        runSimulation()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        simulation_running = False
        pygame.quit()
        sys.exit()