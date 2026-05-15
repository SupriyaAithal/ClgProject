var usingRAG = true;

var selectedNodeId = '';
var addNodeType = '';
var nodeId = node = nodeType = nodeName = nodeDescription = "";
var selectedEdge = "";
var nodeTypeRelations = {};
var nodes = network.body.nodes;
var firstClickedNode = secondClickedNode = tempEdge = null;
var lastPosition = null;
var lastZoom = null;
var canvasPosition = null;

window.addEventListener('DOMContentLoaded', (event) => {
    nodes = network.body.nodes;
    loadLastPosition();
});
// window.onload = loadLastPosition;

// Sample network data
const networkData = {
    "nodes": [
        {
            "id": "12",
            "name": "Difficulty Swallowing",
            "node_type": "Symptoms",
            "description": "Trouble swallowing food, liquids, or saliva",
            "cpd": {
                "state_labels": [
                    "Dysphagia with Coughing",
                    "Dysphagia with Regurgitation",
                    "Mild Dysphagia",
                    "Moderate Dysphagia",
                    "Painful Swallowing",
                    "Severe Dysphagia"
                ],
                "state_labels_description": [
                    "Difficulty swallowing with frequent coughing or choking",
                    "Difficulty swallowing with food or liquids coming back up into the mouth",
                    "Occasional difficulty swallowing, often with solids",
                    "Frequent difficulty swallowing, with both solids and liquids",
                    "Swallowing accompanied by pain or discomfort",
                    "Persistent difficulty swallowing, with significant weight loss and nutritional deficiency"
                ],
                "parents": [0],
                "parents_state_amount": [],
                "probabilities_values": []
            },
            "x": 898,
            "y": -336
        },
        // Add other nodes as needed
    ]
};

network.on("click", function(params) {
    if (params.nodes.length > 0 && params.event.srcEvent.ctrlKey) {
        createNewEdge(params);
    }
    else if (params.nodes.length > 0) {
        makeNodeMenu(params);
        highlightNodeSize();
    } 
    else if (params.edges.length > 0) {
        makeEdgeMenu(params);
    }
    else if(params.event.srcEvent.ctrlKey){
        showAddNodeMenu();
    } 
    else if (params.event.srcEvent.shiftKey) {
        showSearchNode(params);
    }
    else {
        restoreNodeSize();
        closeEdgeMenu();
        hideContextMenu();
        document.getElementById('search-node-menu').style.display = "none";
    }
});

network.on('dragStart', function(params){
    if (params.nodes.length > 0) {
        nodeId = params.nodes[0];
        
        var connectedNodes = network.getConnectedNodes(nodeId);
       // Increase size of the connected nodes
        connectedNodes.forEach(function(nodeId) {
            network.body.data.nodes.update({id: nodeId, size: 15});  // Increase connected node size
        });
    }
})

network.on('dragEnd', function(params){
    var positions = network.getPositions();
    
    fetch('/save_node_positions', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(positions)
    })
    .then(response => response.json())
    .then(data => {
        // alert('Node positions saved successfully!');
    })
    .catch(error => console.error('Error saving node positions:', error));
});

 // Capture the position and zoom level on each interaction
 network.on("afterDrawing", function() {
    saveLastPosition();
});

// Handle right-click event (contextmenu) on the network canvas
network.on('oncontext', function (params) {
    params.event.preventDefault();  // Prevent the default browser context menu
    canvasPosition = params.pointer.DOM;  // Get the click position on the canvas
    showContextMenu(canvasPosition.x, canvasPosition.y);  // Show the custom menu
});

function showSearchNode(params){
    popupSearchNode = document.getElementById('search-node-menu');
    popupSearchNode.style.display = 'block';
    popupSearchNode.style.left = params.pointer.DOM.x + "px";
    popupSearchNode.style.top = params.pointer.DOM.y  + "px";
    makeDraggable(popupSearchNode);
    // Fetch available nodes and populate the dropdown
    fetch('nodes')
        .then(response => response.json())
        .then(data => {
            const targetNodeSelect = document.getElementById('target-node-id');
            targetNodeSelect.innerHTML = ''; // Clear existing options
            data.nodes.forEach(node => {
                const option = document.createElement('option');
                option.value = node.id || 'none';
                
                const displayText = (node.id && node.name && node.node_type) ? `${node.id} - ${node.name} [${node.node_type}]` :
                                    node.id && node.name ? `${node.id} - ${node.name}` :
                                    node.id && node.node_type ? `${node.id} [${node.node_type}]` :
                                    node.name && node.node_type ? `${node.name} [${node.node_type}]` :
                                    node.id ? node.id :
                                    node.name ? node.name :
                                    node.node_type ? `[${node.node_type}]` :
                                    'None';
                                    
                option.textContent = displayText;
                targetNodeSelect.appendChild(option);
            });
            
        });
}
// Function to show the context menu at a specific position
function showContextMenu(x, y) {
    var floatingMenu = document.getElementById('floating-header');
    floatingMenu.style.left = x + 'px';
    floatingMenu.style.top = y + 'px';
    floatingMenu.style.display = 'block';
}

// Function to hide the context menu
function hideContextMenu() {
    header.style.display = 'none';
}


function makeNodeMenu(params){
    nodeId = params.nodes[0];
    node = nodes[nodeId];
    nodeType = node.options.type;
    nodeName = node.options.name;
    nodeDescription = node.options.description;
    var menu = document.getElementById("node-menu");
    document.getElementById("node-menu-title").textContent = nodeType + ": " + nodeName;
    var nodeDescriptionElement = document.getElementById('node-description');
    var nodeStates = document.getElementById('node-states');
    nodeDescriptionElement.textContent = nodeDescription;
    nodeStates.textContent = node.options.all_labels;
    // nodeDescriptionElement.forEach(function(element) {
    //     element.textContent = nodeDescription;
    // });
    menu.style.display = "block";
    menu.style.left = params.event.center.x + "px";
    menu.style.top = params.event.center.y + "px";
    selectedNodeId = nodeId;

    makeDraggable(menu);
}

function makeEdgeMenu(params){
    var edgeId = params.edges[0];
    var edge = edges.get(edgeId);
    
    var edgeMenu = document.getElementById("edge-menu");
    edgeMenu.style.display = "block";
    edgeMenu.style.left = params.event.center.x + "px";
    edgeMenu.style.top = params.event.center.y + "px";
    
    // Store the clicked edge details for use in remove function
    selectedEdge = edge;

    makeDraggable(edgeMenu);
}

function highlightNodeSize(){
    var connectedNodes = network.getConnectedNodes(nodeId);
    var connectedEdges = network.getConnectedEdges(nodeId);

    // Increase size of the connected nodes
    connectedNodes.forEach(function(nodeId) {
        network.body.data.nodes.update({id: nodeId, size: 15});  // Increase connected node size
    });
}

function restoreNodeSize(){
    // Reset all nodes and edges to default size and width
    network.body.data.nodes.update(network.body.data.nodes.getIds().map(function(id) {
        return {id: id, size: 10};  // Default node size
    }));
    var menu = document.getElementById("node-menu");
    menu.style.display = "none";
}

function createNewEdge(params){
    if (firstClickedNode === null) {
        firstClickedNode = params.nodes[0];  // Store the first clicked node
    } else {
        var secondClickedNode = params.nodes[1];  // Get the second clicked node
        if (firstClickedNode !== secondClickedNode) {
            // Add an edge between the first and second node
            network.body.data.edges.add({
                from: firstClickedNode,
                to: secondClickedNode
            });

            // Send the selected source and target nodes to the server
            fetch('/add_edge', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ 
                    source_node: firstClickedNode, // Assume selectedNodeId is set when a node is clicked
                    target_node: secondClickedNode 
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    location.reload(); // Optionally reload the page to reflect changes
                } else {
                    alert('Error adding edge: ' + data.error);
                }
            })
            .catch(error => {
                console.error('Error:', error);
                alert('An error occurred while adding the edge.');
            });
        }
        logInteraction('adding_edge', {"from": firstClickedNode, "to": secondClickedNode});

        firstClickedNode = null;  // Reset after adding the edge
        tempEdge = null;  // Clear the temporary edge reference

    }
}

// Load the last position and zoom level from session storage when the page loads
function loadLastPosition() {
    var storedPosition = sessionStorage.getItem("networkPosition");
    var storedZoom = sessionStorage.getItem("networkZoom");
    if (storedPosition && storedZoom) {
        lastPosition = JSON.parse(storedPosition);
        lastZoom = parseFloat(storedZoom);
        network.moveTo({
            position: lastPosition,
            scale: lastZoom,
            animation: {
                duration: 100  // Smooth transition to the last position
            }
        });
    }
    saveLastPosition();
}

// Save the current position and zoom level to session storage
function saveLastPosition() {
    var viewPosition = network.getViewPosition();
    var scale = network.getScale();
    sessionStorage.setItem("networkPosition", JSON.stringify(viewPosition));  // Save position
    sessionStorage.setItem("networkZoom", scale);  // Save zoom level
}

function makeDraggable(element) {
    var pos1 = 0, pos2 = 0, pos3 = 0, pos4 = 0;
    if (document.getElementById(element.id + "-header")) {
        /* if present, the header is where you move the DIV from: */
        document.getElementById(element.id + "-header").onmousedown = dragMouseDown;
    } else {
        /* otherwise, move the DIV from anywhere inside the DIV: */
        element.onmousedown = dragMouseDown;
    }

    function dragMouseDown(e) {
        e = e || window.event;
        // Prevent dragging when clicking on input, textarea, select, etc.
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') {
            return;
        }
        
        e.preventDefault();
        // get the mouse cursor position at startup:
        pos3 = e.clientX;
        pos4 = e.clientY;
        document.onmouseup = closeDragElement;
        // call a function whenever the cursor moves:
        document.onmousemove = elementDrag;
    }

    function elementDrag(e) {
        e = e || window.event;
        e.preventDefault();
        // calculate the new cursor position:
        pos1 = pos3 - e.clientX;
        pos2 = pos4 - e.clientY;
        pos3 = e.clientX;
        pos4 = e.clientY;
        // set the element's new position:
        element.style.top = (element.offsetTop - pos2) + "px";
        element.style.left = (element.offsetLeft - pos1) + "px";
    }

    function closeDragElement() {
        /* stop moving when mouse button is released: */
        document.onmouseup = null;
        document.onmousemove = null;
    }
}

// Close the popup if the user clicks outside of it
window.onclick = function(event) {
    var popup = document.getElementById('add-node-popup');
    if (event.target == popup) {
        popup.style.display = 'none';
    }
    var popup1 = document.getElementById('add-edge-popup');
    var popup2 = document.getElementById('edit-node-popup');
    if (event.target == popup1) {
        popup1.style.display = 'none';
    }
    if (event.target == popup2) {
        popup2.style.display = 'none';
    }
}



let typingTimeout;

// Function to log interaction data to the Flask API
function logInteraction(eventType, eventDetails) {
    const interactionData = {
        event_type: eventType,
        event_details: eventDetails,
        timestamp: new Date().toISOString(),
        username: username  // Pass the username from Flask session
    };

    // Send interaction data to Flask API
    fetch('/log_interaction', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(interactionData),
    })
    .then(response => response.json())
    .then(data => {
        // console.log('Interaction logged:', data);
    })
    .catch(error => {
        console.error('Error logging interaction:', error);
    });
}

function updateElementsToBeLogged() {
    // Use event delegation for dropdown changes (select elements)
    document.body.addEventListener('change', function(event) {
        if (event.target.tagName === 'SELECT') {
            logInteraction('select_change', {
                select_id: event.target.id,
                selected_value: event.target.value
            });
        }
    });

    // Use event delegation for clicks on menu items
    document.body.addEventListener('click', function(event) {
        if (event.target.classList.contains('menu-item')) {
            logInteraction('node_menu_clicked', {
                menu_id: event.target.id,
                menu_value: event.target.value
            });
        }

        // Handle clicks on close elements
        if (event.target.classList.contains('close')) {
            logInteraction('close_clicked', {
                close_id: event.target.id
            });
        }

        // Handle clicks on buttons
        if (event.target.tagName === 'BUTTON') {
            logInteraction('button_click', {
                button_id: event.target.id,
                button_text: event.target.textContent,
                // button_class: event.target.classList
            });
        }

        // Handle link clicks (internal navigation)
        if (event.target.tagName === 'A') {
            logInteraction('link_click', {
                link_url: event.target.href,
                link_text: event.target.textContent
            });
        }
    });

    // Handle node clicks in the network (direct binding since it's a specific event)
    network.addEventListener('click', function() {
        logInteraction('node_clicked', {
            node_id: nodeId,
            node_name: nodeName
        });
    });

    // Use event delegation for input fields (text, number, checkbox, radio)
    document.body.addEventListener('change', function(event) {
        if (['text', 'number', 'checkbox', 'radio'].includes(event.target.type)) {
            logInteraction('input_change', {
                input_id: event.target.id,
                input_type: event.target.type,
                input_value: event.target.value
            });
        }
    });

    // Use event delegation for textarea input (with typing delay)
    document.body.addEventListener('input', function(event) {
        if (event.target.tagName === 'TEXTAREA') {
            clearTimeout(typingTimeout);
            const textareaElement = event.target;

            typingTimeout = setTimeout(function() {
                logInteraction('textarea_change', {
                    textarea_id: textareaElement.id,
                    textarea_value: textareaElement.value
                });
            }, 2000); // 2-second delay after the user stops typing
        }
    });

    // Use event delegation for form submissions
    document.body.addEventListener('submit', function(event) {
        if (event.target.tagName === 'FORM') {
            logInteraction('form_submit', {
                form_id: event.target.id
            });
        }
    });

    // Log page views when the window loads
    window.addEventListener('load', function() {
        logInteraction('page_view', {
            page_url: window.location.href
        });
    });
}


// Show the loading popup
function showLoadingPopup() {
    const loadingPopup = document.createElement("div");
    loadingPopup.id = "loading-popup";
    loadingPopup.className = "loading-popup";
    loadingPopup.innerHTML = "<div class='loading-content'>Loading, please wait...</div>";
    document.body.appendChild(loadingPopup);
}

// Hide the loading popup
function hideLoadingPopup() {
    const loadingPopup = document.getElementById("loading-popup");
    if (loadingPopup) {
        document.body.removeChild(loadingPopup);
    }
}

// log the session before the user leave
// window.addEventListener('beforeunload', function(){
//     fetch('/auth/logout', {
//         method: 'GET',
//     })
// });

updateElementsToBeLogged();